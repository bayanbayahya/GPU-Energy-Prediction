"""Benchmark all methods, first Test A outer fold, saved fold-specific settings.
Requires authorized corrected feature table and saved aggregate tuning settings.
Training includes calibration; timing excludes search and feature extraction.
"""
import argparse, ast, pickle, time, sys, platform, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict
import sklearn, xgboost
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--features',required=True);p.add_argument('--output',required=True);a=p.parse_args();sys.path.insert(0,a.repo)
from src.models.learners import search_space, EPS
from src.feature_extraction.window_features import BASE_FEATS
from src.evaluation.splits import splits
from src.baselines.rules import baselines
T=pd.read_csv(a.features,dtype={'job':str}).set_index('job'); idx=splits(T,'test_a_unseen_jobs',0,5)[0][1];tr=T.drop(idx);te=T.loc[idx]
params=pd.read_csv(Path(a.repo)/'results/experiment_1/best_params_and_calibration.csv');params=params[(params.seed==0)&(params.scheme=='test_a_unseen_jobs')&(params.split=='fold1')]
models=['global_median','family_average','early_power_rule','early_power_rule_cal','ridge','random_forest','xgboost','mlp','two_step']
rows=[];base_expected,_=baselines(tr,te,0)
def measure(fn,n):
    v=[]
    for _ in range(n):
        t=time.perf_counter(); out=fn();v.append(time.perf_counter()-t)
    return out,float(np.median(v))
def base_fit(name):
    if name=='global_median': return {'value':float(tr.e_rem.median())}
    if name=='family_average': return {'family':tr.groupby('family').e_rem.mean().to_dict(),'fallback':float(tr.e_rem.mean())}
    obj={'family':tr.groupby('family').rem_minutes.median().to_dict(),'fallback':float(tr.rem_minutes.median()),'ratio':1.}
    if name=='early_power_rule_cal': _,obj['ratio']=baselines(tr,tr,0)
    return obj
def base_predict(name,obj):
    if name=='global_median':return np.full(len(te),obj['value'])
    x=te.family.map(obj['family']).fillna(obj['fallback']).to_numpy()
    return x if name=='family_average' else x*te.p_mean.to_numpy()/60000*obj['ratio']
for name in models:
    if name in models[:4]:
        obj,fit=measure(lambda:base_fit(name),20)
        predict=lambda:base_predict(name,obj)
        assert np.allclose(predict(),base_expected[name])
    else:
        est,space=search_space(name,0); row=params[params.model==name].iloc[0]; bp={}
        for key in space:
            v=row[key]
            if pd.isna(v): v=None
            elif key.endswith('hidden_layer_sizes'):v=ast.literal_eval(str(v))
            elif key in ('max_depth','min_samples_leaf','n_estimators','min_child_weight'):v=int(float(v))
            else:v=float(v)
            bp[key]=v
        est.set_params(**bp);y=np.log(tr.rem_minutes if name=='two_step' else tr.e_rem+EPS)
        def fit_model():
            m=clone(est).fit(tr[BASE_FEATS],y);oof=np.clip(cross_val_predict(clone(est),tr[BASE_FEATS],y,cv=KFold(3,shuffle=True,random_state=0)),y.min(),y.max());
            ratio=float(tr.e_rem.sum()/(tr.p_mean*np.exp(oof)/60000).sum()) if name=='two_step' else float((tr.e_rem+EPS).sum()/np.exp(oof).sum())
            return {'model':m,'lo':float(y.min()),'hi':float(y.max()),'ratio':ratio}
        obj,fit=measure(fit_model,1)
        def predict():
            raw=np.exp(np.clip(obj['model'].predict(te[BASE_FEATS]),obj['lo'],obj['hi']))
            return raw*te.p_mean.to_numpy()/60000*obj['ratio'] if name=='two_step' else np.clip(raw*obj['ratio']-EPS,0,None)
    _,lat=measure(predict,30)
    rows.append(dict(model=name,size_KiB=len(pickle.dumps(obj))/1024,train_s=fit,predict_ms_per_1000_jobs=lat/len(te)*1e6));print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(a.output,index=False)
Path(a.output).with_suffix('.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),sklearn=sklearn.__version__,xgboost=xgboost.__version__,train=len(tr),test=len(te),seed=0,fold='fold1',baseline_train_reps=20,ml_train_reps=1,predict_reps=30,definition='pickle fitted payload; fit including training-only calibration, excluding tuning; prediction includes mapping or inverse transform/calibration, excludes feature extraction'),indent=2))
