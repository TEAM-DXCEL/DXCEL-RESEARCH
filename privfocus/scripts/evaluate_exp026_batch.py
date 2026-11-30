"""Evaluate a new run and equal-sized controls from existing DP outputs only."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from exp026_common import (ROOT, RESULT, DATA, CONFIG, PYTHON, read_json, save_json, sha, now, verify_sources)
from prepare_exp022_data import encode


def evaluate(dataset, folder):
    with (folder/'evaluation.log').open('a') as log:
        proc = subprocess.run([str(PYTHON), '-u', str(ROOT/'scripts/evaluate_exp026_run.py'),
            '--dataset', dataset, '--run', str(folder)], cwd=ROOT,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    assert proc.returncode == 0, f'Evaluation failed: {folder}/evaluation.log'
    assert read_json(folder/'evaluation_status.json')['status'] == 'passed'


def extra_metrics(dataset, folder, train, schema, cfg):
    cats = [c for c,s in schema['fields'].items() if s['type']=='cat' and c!=schema['target']]
    nums = [c for c,s in schema['fields'].items() if s['type']!='cat']
    dtypes = {c:str for c,s in schema['fields'].items() if s['type']=='cat'}
    syn = pd.read_csv(folder/'synthetic.csv', dtype=dtypes, keep_default_na=False)
    rng = np.random.default_rng(cfg['evaluation']['seed'])
    n = min(2000, len(train), len(syn))
    a = train.iloc[np.sort(rng.choice(len(train), n, replace=False))].reset_index(drop=True)
    b = syn.iloc[np.sort(rng.choice(len(syn), n, replace=False))].reset_index(drop=True)
    ea,_,_ = encode(a, schema, cfg['bin_count'])
    eb,_,_ = encode(b, schema, cfg['bin_count'])
    for c in nums:
        a[c] = ea[c].to_numpy()
        b[c] = eb[c].to_numpy()
    features = pd.concat([a,b], ignore_index=True)[cats+nums]
    y = np.r_[np.zeros(n,dtype=int),np.ones(n,dtype=int)]
    transform = ColumnTransformer([
        ('cats', OneHotEncoder(categories=[schema['fields'][c]['categories'] for c in cats], handle_unknown='ignore'), cats),
        ('nums', 'passthrough', nums)])
    model = Pipeline([('input',transform),('model',XGBClassifier(**cfg['evaluation']['xgboost'],
        random_state=cfg['evaluation']['seed'],eval_metric='logloss'))])
    pred = cross_val_predict(model, features, y, cv=StratifiedKFold(3,shuffle=True,random_state=cfg['evaluation']['seed']),
        method='predict_proba',n_jobs=1)[:,1]
    save_json(folder/'fidelity_c2st_binned.json', dict(roc_auc=float(roc_auc_score(y,pred)), real_rows=n,
        synthetic_rows=n, folds=3, target_included=False, representation='public numeric bins; numerical passthrough, categorical one-hot'))
    profiles = []
    for c,sp in schema['fields'].items():
        if sp['type'] == 'cat':
            continue
        values = [v for v in [0,-1] if sp['min']<=v<=sp['max']]
        for v in values:
            profiles.append(dict(column=c,value=v,real_proportion=float((train[c]==v).mean()),
                synthetic_proportion=float((syn[c]==v).mean()),real_rows=len(train),synthetic_rows=len(syn)))
    pd.DataFrame(profiles).to_csv(folder/'point_mass_check.csv',index=False)
    save_json(folder/'diversity.json',dict(rows=len(syn),exact_duplicate_excess=int(syn.duplicated().sum()),
        unique_record_ratio=float(len(syn.drop_duplicates())/len(syn)),
        numeric_unique_counts={c:int(syn[c].nunique()) for c in nums}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    start = time.monotonic()
    run = Path(args.run)
    status = dict(status='running',started_utc=now(),dataset=args.dataset,controls=[])
    save_json(run/'evaluation_batch_status.json',status)
    verify_sources()
    cfg = read_json(CONFIG)
    schema = read_json(DATA/args.dataset/'schema.json')
    dtypes = {c:str for c,s in schema['fields'].items() if s['type']=='cat'}
    train = pd.read_csv(DATA/args.dataset/'train.csv',dtype=dtypes,keep_default_na=False)
    meta = read_json(run/'run_metadata.json')
    try:
        evaluate(args.dataset,run)
        extra_metrics(args.dataset,run,train,schema,cfg)
        old_state = read_json(ROOT/'results/exp022_dp_benchmark/supervisor_status.json')
        n = cfg['synthetic_n'][args.dataset]
        for model in ['tabpe','aim','privpgd']:
            rid = f'main/{args.dataset}/{model}/eps{meta["epsilon"]:g}_seed{meta["seed"]}'
            old = next((r for r in old_state['runs'] if r['id']==rid), None)
            evidence = dict(model=model,source_run_id=rid)
            if old is None or old['status'] != 'passed':
                evidence.update(status='skipped',reason='No completed EXP-022 run for this combination')
                status['controls'].append(evidence)
                save_json(run/'evaluation_batch_status.json',status)
                continue
            source = Path(old['output'])/'synthetic.csv'
            digest = sha(source)
            folder = run/'matched_controls'/model
            folder.mkdir(parents=True,exist_ok=True)
            control = pd.read_csv(source,dtype=dtypes,keep_default_na=False)
            assert len(control)>=n
            ids = np.sort(np.random.default_rng(cfg['evaluation']['seed']).choice(len(control),n,replace=False))
            control.iloc[ids].to_csv(folder/'synthetic.csv',index=False)
            save_json(folder/'postprocessing_provenance.json',dict(source=str(source),source_sha256=digest,
                source_rows=len(control),selected_rows=n,seed=cfg['evaluation']['seed'],private_measurements_added=False))
            try:
                evaluate(args.dataset,folder)
                extra_metrics(args.dataset,folder,train,schema,cfg)
                assert sha(source)==digest,'Original DP output changed'
                ev = read_json(folder/'evaluation_summary.json')
                evidence.update(status='passed',output=str(folder),c2st_auc=ev['c2st_auc'],
                    c2st_binned_auc=read_json(folder/'fidelity_c2st_binned.json')['roc_auc'])
            except Exception as exc:
                evidence.update(status='failed',error=repr(exc),output=str(folder))
                traceback.print_exc()
            status['controls'].append(evidence)
            save_json(run/'evaluation_batch_status.json',status)
        native = read_json(run/'evaluation_summary.json')
        rows = [dict(model='tabpe_new',status='passed',output=str(run),c2st_auc=native['c2st_auc'],
            c2st_binned_auc=read_json(run/'fidelity_c2st_binned.json')['roc_auc'])] + status['controls']
        pd.DataFrame(rows).to_csv(run/'comparison_summary.csv',index=False)
        verify_sources()
        status.update(status='passed',finished_utc=now(),elapsed_seconds=time.monotonic()-start,
            source_inputs_unchanged=True,control_failures=sum(r['status']=='failed' for r in status['controls']),
            control_skipped=sum(r['status']=='skipped' for r in status['controls']))
    except BaseException as exc:
        status.update(status='failed',error=repr(exc),finished_utc=now(),elapsed_seconds=time.monotonic()-start)
        traceback.print_exc()
        raise
    finally:
        save_json(run/'evaluation_batch_status.json',status)
        print(status,flush=True)


if __name__=='__main__':
    main()
