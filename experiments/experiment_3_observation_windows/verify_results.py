"""Audit aggregate results. Run from repository root, with PYTHONPATH=."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,numpy as np,pandas as pd
from src.evaluation.splits import splits
from src.statistical_analysis.bootstrap import cluster_boot
from src.feature_extraction.window_features import BASE_FEATS, truncation_test
cache=Path(sys.argv[1]);out=Path(sys.argv[2]);data=Path(sys.argv[3]);W=[10,30,60,180];D={w:pd.read_pickle(cache/f'feature_{w}.pkl') for w in W};ids=D[180].index;groups=D[180].model.to_numpy();methods=['baselines','ridge','random_forest','xgboost','mlp','two_step'];P={};coverage=[];family=[]
for w in W:
 t=D[w].loc[ids];assert len(t)==1485;assert (t.minutes>w).all();assert np.isfinite(t[BASE_FEATS]).all().all();assert np.allclose(t.e_total,D[180].e_total)
 coverage.append(dict(window_min=w,eligible_jobs=len(D[w]),common_jobs=len(t),families=t.family.nunique(),variants=t.model.nunique(),median_coverage=t.window_coverage.median(),min_coverage=t.window_coverage.min(),median_energy_observed_pct=100*(t.e_first_true/t.e_total).median()))
 for seed in range(5):
  assert all(list(te)==list(splits(D[10].loc[ids],'test_a_unseen_jobs',seed,5)[i][1]) for i,(_,te) in enumerate(splits(t,'test_a_unseen_jobs',seed,5)))
  for comp in (['extended'] if w==10 else ['extended','early_same_target']):
   for m in methods:
    g,_=pd.read_pickle(cache/f'fixed_common_{w}_{comp}_{seed}_{m}.pkl')
    for model,h in g.groupby('model'):
     h=h.set_index('job').loc[ids];assert len(h)==len(ids);assert h.index.is_unique;assert np.allclose(h.true,t.e_rem);assert np.isfinite(h.pred).all();P[w,comp,seed,model]=h.pred.to_numpy()
for f,n in D[180].family.value_counts().items():family.append(dict(family=f,jobs=n))
pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False);pd.DataFrame(family).to_csv(out/'family_counts.csv',index=False)
rows=[];pv=[];rng={n:np.random.default_rng([n,7]).multinomial(n*30,np.full(len(ids),1/len(ids)),size=1000).astype(float) for n in [10,50,200]};truth=D[180].e_total.to_numpy()
for model in sorted({k[-1] for k in P}):
 for w in W:
  t=D[w].loc[ids];err=np.mean([abs(P[w,'extended',s,model]-t.e_rem.to_numpy()) for s in range(5)],axis=0)
  if w!=10:
   for comp in ['baseline_10min','early_same_target']:
    other=np.mean([abs(P[10,'extended',s,model]-D[10].loc[ids].e_rem.to_numpy()) if comp=='baseline_10min' else abs(P[w,comp,s,model]-t.e_rem.to_numpy()) for s in range(5)],axis=0)
    d,lo,hi=cluster_boot(err,other,groups,2000,0);rows.append(dict(window_min=w,model=model,comparison=comp,extended_mae=err.mean(),reference_mae=other.mean(),delta_mae=d,relative_improvement_pct=-100*d/other.mean(),ci_low=lo,ci_high=hi))
  for n,C in rng.items():
   et=C@truth/30
   for seed in range(5):
    ep=C@(t.e_first.to_numpy()+P[w,'extended',seed,model])/30;e=(ep-et)/et*100
    pv.append(dict(model=model,window_min=w,jobs_per_day=n,seed=seed,within_5pct=100*(abs(e)<=5).mean(),mean_error_pct=e.mean(),true_daily_kwh=et.mean(),pred_daily_kwh=ep.mean(),true_jeddah_kwp=et.mean()*1.4/(5.93*.8),pred_jeddah_kwp=ep.mean()*1.4/(5.93*.8),true_holyoke_kwp=et.mean()*1.4/(3.84*.8),pred_holyoke_kwp=ep.mean()*1.4/(3.84*.8)))
pd.DataFrame(rows).to_csv(out/'paired_mean_seed_errors.csv',index=False);p=pd.DataFrame(pv);p.to_csv(out/'pv_per_seed.csv',index=False);p.groupby(['model','window_min','jobs_per_day']).agg(within_5pct_mean=('within_5pct','mean'),within_5pct_sd=('within_5pct','std'),true_daily_kwh=('true_daily_kwh','mean'),pred_daily_kwh=('pred_daily_kwh','mean'),mean_error_pct=('mean_error_pct','mean'),true_jeddah_kwp=('true_jeddah_kwp','mean'),pred_jeddah_kwp=('pred_jeddah_kwp','mean'),true_holyoke_kwp=('true_holyoke_kwp','mean'),pred_holyoke_kwp=('pred_holyoke_kwp','mean')).reset_index().to_csv(out/'pv_mean_seed_metrics.csv',index=False)
# Re-check a deterministic family-stratified sample against the original minute table.
from src.preprocessing.cleaning import gpu_tables,start_minute
from src.feature_extraction.window_features import window,features,FEATS_RAW
sample=[]
for f,g in D[180].groupby('family'):sample.extend(g.sample(n=min(12,len(g)),random_state=0).index)
raw=pd.concat([c[c.job.isin(sample)] for c in pd.read_csv(data/'minute_series_all.csv.gz',dtype={'job':str,'file':str},chunksize=200000)],ignore_index=True);raw['gid']=raw.file+'_g'+raw.gpu_index.astype(str);jobs=dict(list(raw.groupby('job',sort=False)));checks=[]
for w in W:
 result=truncation_test(jobs,sample,w);n_bad=int((result.start_changed | result.features_changed.ne('')).sum());maxdiff=0.
 for j in sample:
  g=gpu_tables(jobs[j]);A,n,*_=window(g,start_minute(g),w);f=features(A,n,w);maxdiff=max(maxdiff,max(abs(f[c]-D[w].loc[j,c]) for c in FEATS_RAW))
 checks.append(dict(window_min=w,jobs_checked=len(sample),truncation_mismatches=n_bad,max_cached_feature_abs_difference=maxdiff));assert n_bad==0 and maxdiff<1e-8
pd.DataFrame(checks).to_csv(out/'leakage_sample_checks.csv',index=False)
print('coverage',coverage,'sample checks',checks)
