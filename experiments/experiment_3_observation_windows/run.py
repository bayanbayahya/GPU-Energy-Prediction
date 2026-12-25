"""Final Experiment 3 entry point; run from repository root with python -m."""
from pathlib import Path
import os, subprocess, sys, shutil
from src.config import minutes_file, restricted_dir, public_dir, ROOT
from src.data_access import feature_table

def main():
    cache=restricted_dir('experiment_3')/'four_windows'; cache.mkdir(parents=True,exist_ok=True)
    inputs=cache/'inputs'; inputs.mkdir(exist_ok=True)
    T=feature_table(10,30,experiment='experiment_3')
    if len(T)!=3090: raise ValueError(f'Expected 3090 jobs, got {len(T)}. Validate the study input.')
    T.to_csv(inputs/'features_10min_3090_jobs.csv.gz')
    raw=minutes_file().resolve(); link=inputs/'minute_series_all.csv.gz'
    if link.exists():
        if link.is_symlink() and link.resolve()!=raw: raise RuntimeError('Input changed: clear private cache first')
    else:
        try: link.symlink_to(raw)
        except OSError: shutil.copy2(raw,link)
    here=Path(__file__).parent; out=public_dir('experiment_3')
    env=dict(os.environ);env['PYTHONPATH']=str(ROOT)
    for args in [('run_experiment.py',inputs,cache,'fixed'),('summarize.py',cache,out,'fixed'),('verify_results.py',cache,out,inputs)]:
        subprocess.run([sys.executable,str(here/args[0]),*map(str,args[1:])],cwd=ROOT,env=env,check=True)

if __name__=='__main__':main()
