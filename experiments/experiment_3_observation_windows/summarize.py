"""Aggregate private checkpoints without publishing individual job records."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys
import pandas as pd,numpy as np
from src.evaluation.metrics import scores
from src.statistical_analysis.bootstrap import cluster_boot,wilson
cache=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);mode=sys.argv[3] if len(sys.argv)>3 else 'fixed'
W=[10,30,60,180];D={w:pd.read_pickle(cache/f'feature_{w}.pkl') for w in W};ids=D[180].index;frames={}
for w in W:
 b=D[w].loc[ids];frames['common',w,'extended']=b
 if w!=10:frames['common',w,'early_same_target']=b

models=['baselines','ridge','random_forest','xgboost','mlp','two_step'];rows=[];means=[];pv=[];pairs=[];status=[];parameters=[];preds={};counts={}
for (pop,w,comp),target in frames.items():
 srcpop=pop;order=target.index;truth=target.e_total.to_numpy();obs=target.e_first.to_numpy()
 for method in models:
  groups=[]
  for seed in range(5):
   p=cache/(mode+'_'+'_'.join(map(str,(srcpop,w,comp,seed,method)))+'.pkl')
   if p.exists():
    g,pa=pd.read_pickle(p);groups.append(g)
    for x in pa:parameters.append(dict(population=pop,window_min=w,comparison=comp,seed=seed,model=method,**x))
  status.append(dict(population=pop,window_min=w,comparison=comp,method=method,seeds_completed=len(groups),seeds_required=5,status='complete' if len(groups)==5 else 'partial' if groups else 'not run'))
  if not groups:continue
  P=pd.concat(groups,ignore_index=True)
  for m,g in P.groupby('model'):
   seeds=sorted(g.seed.unique());keys=dict(population=pop,window_min=w,comparison=comp,model=m,n_seeds_completed=len(seeds));temp=[]
   for seed,h in g.groupby('seed'):
    h=h.set_index('job').loc[order];s=scores(h.true,h.pred).to_dict();s['total_MAPE_pct']=scores(truth,obs+h.pred.to_numpy()).MAPE_pct;s['runtime_MAE_minutes']=abs(h.pred_minutes-h.true_minutes).mean();r=dict(**keys,seed=seed,**s);rows.append(r);temp.append(s)
   avg=g.groupby('job').agg(pred=('pred','mean'),true=('true','first'),pred_minutes=('pred_minutes','mean'),true_minutes=('true_minutes','first')).loc[order];preds[pop,w,comp,m]=(avg,seeds)
   s=scores(avg.true,avg.pred).to_dict();s['total_MAPE_pct']=scores(truth,obs+avg.pred.to_numpy()).MAPE_pct;s['runtime_MAE_minutes']=abs(avg.pred_minutes-avg.true_minutes).mean();mean=pd.DataFrame(temp).mean();sd=pd.DataFrame(temp).std(ddof=1)
   means.append(dict(**keys,**s,MAE_seed_metric_mean=mean.MAE_kwh,MAE_seed_metric_sd=sd.MAE_kwh,MAPE_seed_metric_mean=mean.MAPE_pct,MAPE_seed_metric_sd=sd.MAPE_pct))
   for n in [10,50,200]:
    key=(pop,len(order),n)
    if key not in counts:counts[key]=np.random.default_rng([n,7]).multinomial(n*30,np.full(len(order),1/len(order)),size=1000).astype(float)
    C=counts[key];et=C@truth/30;ep=C@(obs+avg.pred.to_numpy())/30;e=(ep-et)/et*100;success=int((abs(e)<=5).sum());lo,hi=wilson(success,1000)
    pv.append(dict(**keys,jobs_per_day=n,within_5pct=success/10,ci_low=lo*100,ci_high=hi*100,mean_error_pct=e.mean(),true_daily_kwh=et.mean(),pred_daily_kwh=ep.mean()))
for (pop,w,comp,m),(a,seeds) in preds.items():
 if comp!='extended' or w==10 or (pop,w,'early_same_target',m) not in preds:continue
 b,bs=preds[pop,w,'early_same_target',m]
 if seeds!=bs:continue
 assert np.allclose(a.true,b.true);ea=abs(a.pred-a.true);eb=abs(b.pred-b.true);d,lo,hi=cluster_boot(ea,eb,frames[pop,w,comp].model.to_numpy(),2000,0)
 pairs.append(dict(population=pop,window_min=w,model=m,n_seeds_completed=len(seeds),extended_mae=ea.mean(),early_mae=eb.mean(),delta_mae=d,relative_improvement_pct=-100*d/eb.mean(),ci_low=lo,ci_high=hi))
for fn,data in [('per_seed_metrics',rows),('seed_mean_metrics',means),('pv',pv),('paired',pairs),('status',status),('parameters',parameters)]:
 if data: pd.DataFrame(data).to_csv(out/f'{mode}_{fn}.csv',index=False)
print(pd.DataFrame(status).groupby(['method','status']).size().to_string())
