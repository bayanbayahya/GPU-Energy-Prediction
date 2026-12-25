import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold,cross_val_predict
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from src.baselines.rules import rule_minutes
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from src.preprocessing.cleaning import gpu_tables,start_minute,truth_power
from src.feature_extraction.window_features import window,features,add_derived,BASE_FEATS
from src.evaluation.splits import splits
from src.baselines.rules import baselines
from src.evaluation.metrics import scores
from src.statistical_analysis.bootstrap import cluster_boot
from src.solar_sizing.pv import draw,pv_error
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
W=[10,30,60,180]
T=pd.read_csv((root/'features_10min_3090_jobs.csv.gz' if (root/'features_10min_3090_jobs.csv.gz').exists() else root/'f10.csv.gz'),dtype={'job':str}).set_index('job');ids=T.index;cohort=set(ids)
if all((out/f"feature_{w}.pkl").exists() for w in W):
 D={w:pd.read_pickle(out/f"feature_{w}.pkl") for w in W}
else:
 raw=pd.concat([c[c.job.isin(cohort)] for c in pd.read_csv(root/'minute_series_all.csv.gz',dtype={'job':str,'file':str},chunksize=200000)],ignore_index=True)
 raw['gid']=raw.file+'_g'+raw.gpu_index.astype(str);rows={w:[] for w in W}
 from concurrent.futures import ProcessPoolExecutor
 jobs={j:g for j,g in raw.groupby('job',sort=False)}
 def extract(j):
  g=jobs[j];gpu=gpu_tables(g);t0=start_minute(gpu);power=truth_power(gpu,t0);ret=[]
  for w in W:
   if len(power)<=w:continue
   A,n,_,_,cov,comp=window(gpu,t0,w);f=features(A,n,w);rest=power[w:]
   ret.append((w,dict(job=j,family=g.family.iloc[0],model=g.model.iloc[0],**f,e_first_true=power[:w].sum()/60000,e_rem=rest.sum()/60000,rem_minutes=len(rest),minutes=len(power),window_coverage=cov)))
  return ret
 with ProcessPoolExecutor(max_workers=4) as pool:
  for i,rr in enumerate(pool.map(extract,jobs,chunksize=8)):
   for w,r in rr:rows[w].append(r)
   if (i+1)%100==0:print('features',i+1,flush=True)
 D={w:add_derived(pd.DataFrame(rows[w]).set_index('job')).loc[T.index[T.minutes>w]] for w in W}
 for w in W: D[w].to_pickle(out/f"feature_{w}.pkl")
for w in W: assert np.isfinite(D[w][BASE_FEATS]).all().all()
for w in [10]:
 saved=pd.read_csv((root/'features_10min_3090_jobs.csv.gz' if (root/'features_10min_3090_jobs.csv.gz').exists() else root/'f10.csv.gz'),dtype={'job':str}).set_index('job').loc[ids];cols=BASE_FEATS+['e_first','e_rem','rem_minutes'];print('rebuild',w,'max absolute diff',np.max(np.abs(D[w][cols].values-saved[cols].values)),flush=True)
def fit(name,tr,te,seed):
 ests={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)), 'random_forest':RandomForestRegressor(n_estimators=100,max_depth=8,min_samples_leaf=5,max_features=.7,n_jobs=1,random_state=seed), 'xgboost':XGBRegressor(n_estimators=100,max_depth=3,learning_rate=.05,min_child_weight=3,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=seed,verbosity=0), 'mlp':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),alpha=.001,learning_rate_init=.003,early_stopping=True,max_iter=500,random_state=seed))}
 rt=name=='two_step';est=ests['xgboost' if rt else name]
 y=np.log(tr.rem_minutes if rt else tr.e_rem+.001);oof=np.exp(np.clip(cross_val_predict(clone(est),tr[BASE_FEATS],y,cv=KFold(3,shuffle=True,random_state=seed)),y.min(),y.max()));est.fit(tr[BASE_FEATS],y);p=np.exp(np.clip(est.predict(te[BASE_FEATS]),y.min(),y.max()))
 if rt:return p*te.p_mean.to_numpy()/60000*(tr.e_rem.sum()/(oof*tr.p_mean.to_numpy()/60000).sum()),p
 return np.clip(p*(tr.e_rem+.001).sum()/oof.sum()-.001,0,None),None
# Run from repository root with PYTHONPATH=. Input: authorized audit datasets directory.
# Usage: python run_experiment.py DATA PRIVATE_CACHE fixed [model ...]
# Never publish private cache (job-level data).
import time
mode='fixed'
models=sys.argv[4:] or ['baselines','xgboost','ridge','random_forest','two_step','mlp']
frames={};ids=D[180].index
for w in W:
 b=D[w].loc[ids];frames['common',w,'extended']=b
 if w!=10:
  c=D[10].loc[ids].copy();c['e_rem']=b.e_rem;c['rem_minutes']=b.rem_minutes;frames['common',w,'early_same_target']=c

def task(t):
 pop,w,comp,seed,m=t;X=frames[pop,w,comp];parts=[];pars=[]
 for fold,test in splits(X,'test_a_unseen_jobs',seed,5):
  tr,te=X.drop(test),X.loc[test];assert not set(tr.index)&set(te.index)
  assert list(test)==list(splits(frames['common',10,'extended'],'test_a_unseen_jobs',seed,5)[int(fold[4:])-1][1])
  if m=='baselines':
   base,_=baselines(tr,te,seed);vals=[(n,p,rule_minutes(tr,te) if n=='early_power_rule' else None) for n,p in base.items()]
  else:
   p,rt=fit(m,tr,te,seed)
   vals=[(m,p,rt)]
  for n,p,r in vals:parts.append(pd.DataFrame(dict(job=test,model=n,seed=seed,pred=p,true=te.e_rem.values,pred_minutes=np.nan if r is None else r,true_minutes=te.rem_minutes.values)))
 P=pd.concat(parts);assert len(P)==len(X)*(4 if m=='baselines' else 1);assert not P.duplicated(['job','model']).any();assert np.isfinite(P.pred).all()
 return t,P,pars

def path(t):return out/(mode+'_'+'_'.join(map(str,t))+'.pkl')
all_models=['baselines','xgboost','ridge','random_forest','two_step','mlp']
tasks=[(*k,seed,m) for m in models for k in frames for seed in range(5)];tasks=[t for t in tasks if not path(t).exists()]

if os.getenv('ENDPOINTS_FIRST')=='1':
 priority={('common',10,'extended'):0,('common',180,'extended'):1,('common',180,'early_same_target'):2}
 tasks.sort(key=lambda t:(models.index(t[4]),priority.get(t[:3],3)))
tasks.sort(key=lambda t: (t[2]!='extended', models.index(t[4]),t[1],t[3]))
print('pending',len(tasks),flush=True)
if os.getenv('SUMMARY_ONLY')!='1':
 with ProcessPoolExecutor(max_workers=int(os.getenv('FIT_WORKERS','4'))) as pool:
  for f in as_completed([pool.submit(task,t) for t in tasks]):
   try:
    t,P,pars=f.result();pd.to_pickle((P,pars),path(t));print('done',t,flush=True)
   except Exception as e: raise RuntimeError('Experiment fit failed') from e
