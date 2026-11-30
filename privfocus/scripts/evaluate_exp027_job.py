"""Offline evaluation of fixed snapshots; fixed projected empirical Wasserstein-1."""
import argparse
import csv
import itertools
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import ot
from exp027_common import ROOT, RESULT, CONFIG, DATA, config, verify_sources, read_json, save_json, sha, now
import evaluate_exp026_run as core
from evaluate_exp026_batch import extra_metrics


def projected_wd(real, synth, schema, cfg, folder):
    workload = read_json(RESULT / 'wd_workload.json')[schema['dataset']]
    n = min(cfg['wd']['sample_n'], len(real), len(synth))
    rng = np.random.default_rng(cfg['evaluation']['seed'])
    a = real.iloc[np.sort(rng.choice(len(real), n, replace=False))].reset_index(drop=True)
    b = synth.iloc[np.sort(rng.choice(len(synth), n, replace=False))].reset_index(drop=True)
    distances = {}
    for column, field in schema['fields'].items():
        if field['type'] == 'cat':
            distances[column] = (a[column].astype(str).to_numpy()[:, None] != b[column].astype(str).to_numpy()[None, :]).astype(float)
        else:
            distances[column] = np.abs(a[column].to_numpy(dtype=float)[:, None] - b[column].to_numpy(dtype=float)[None, :]) / (field['max'] - field['min'])
    weights = np.full(n, 1. / n)
    rows = []
    for order, views in workload['views'].items():
        if int(order) != 1 and cfg['wd']['views_per_order'] < len(views):
            views = views[:cfg['wd']['views_per_order']]
        for index, columns in enumerate(views):
            matrix = sum(distances[c] for c in columns) / len(columns)
            # Exact transport for the empirical subsamples, not a discretized histogram or TVD.
            value = float(ot.emd2(weights, weights, matrix, numThreads=1))
            rows.append(dict(order=int(order), view_id=index, columns='|'.join(columns), wd=value,
                real_rows=n, synthetic_rows=n, target_included=schema['target'] in columns,
                ground_cost='mean range-normalized numerical L1 and categorical mismatch'))
    pd.DataFrame(rows).to_csv(folder / 'fidelity_projected_wd.csv', index=False)
    result = {f'wd{order}': float(np.mean([r['wd'] for r in rows if r['order'] == int(order)])) for order in workload['views']}
    save_json(folder / 'fidelity_projected_wd.json', dict(**result, real_rows=n, synthetic_rows=n,
        workload_sha256=sha(RESULT / 'wd_workload.json'),
        interpretation='Mean over pre-registered attribute views on empirical subsamples; not full-combination paper k-WD'))
    return result


def finite_mean(values):
    values = [float(v) for v in values if pd.notna(v)]
    return float(np.mean(values)) if values else None


def evaluate_folder(dataset, folder, data_folder, cfg, iteration):
    schema = read_json(data_folder / 'schema.json')
    dtypes = {c: str for c, s in schema['fields'].items() if s['type'] == 'cat'}
    train = pd.read_csv(data_folder / 'train.csv', dtype=dtypes, keep_default_na=False)
    synth = pd.read_csv(folder / 'synthetic.csv', dtype=dtypes, keep_default_na=False)
    source_hash = sha(folder / 'synthetic.csv')
    old_argv, old_config, old_data = sys.argv, core.CONFIG, core.DATA
    core.CONFIG = CONFIG
    core.DATA = data_folder.parent
    if cfg.get('public_input_only'):
        public_config = data_folder.parent / 'evaluation_protocol.json'
        save_json(public_config, cfg)
        core.CONFIG = public_config
    sys.argv = ['evaluate_exp026_run.py', '--dataset', dataset, '--run', str(folder)]
    try:
        core.main()
    finally:
        sys.argv, core.CONFIG, core.DATA = old_argv, old_config, old_data
    extra_metrics(dataset, folder, train, schema, cfg)
    wd = projected_wd(train, synth, schema, cfg, folder)
    assert source_hash == sha(folder / 'synthetic.csv')
    ev = read_json(folder / 'evaluation_summary.json')
    utility = {u['setting']: u for u in ev['utility']}
    assert utility['TRTR']['status'] == utility['TSTR']['status'] == 'ok'
    positive = str(utility['TSTR']['positive_class'])
    marginal = pd.read_csv(folder / 'fidelity_marginal_classwise.csv', dtype={'scope': str})
    all_rows = marginal.loc[marginal.scope == 'all']
    mia = {str(r['scope']): r for r in ev['privacy_mia']}
    summary = dict(iteration=iteration, output=str(folder), **wd, c2st_auc=ev['c2st_auc'],
        c2st_binned_auc=read_json(folder / 'fidelity_c2st_binned.json')['roc_auc'],
        pair_tvd_mean=ev['pair_tvd_mean'], ks_mean=finite_mean(all_rows.ks_complement),
        w1_mean=finite_mean(all_rows.normalized_wasserstein), categorical_tvd_mean=finite_mean(all_rows.tvd),
        trtr_pr_auc=utility['TRTR']['pr_auc'], tstr_pr_auc=utility['TSTR']['pr_auc'],
        pr_auc_retention=utility['TSTR']['pr_auc'] / utility['TRTR']['pr_auc'],
        tstr_roc_auc=utility['TSTR']['roc_auc'], tstr_f1=utility['TSTR']['f1'],
        mia_auc=mia['all'].get('auc'), mia_positive_auc=mia.get(positive, {}).get('auc'),
        mia_tpr1=mia['all'].get('tpr_at_fpr_1pct'), mia_tpr5=mia['all'].get('tpr_at_fpr_5pct'),
        exact_match_train=ev['dcr']['exact_match_to_train_rate'],
        unique_record_ratio=read_json(folder / 'diversity.json')['unique_record_ratio'],
        synthetic_n=len(synth), synthetic_sha256=source_hash)
    save_json(folder / 'exp027_evaluation_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--public-root')
    args = parser.parse_args()
    verify_sources()
    cfg, data_folder = config(args.dataset, args.public_root)
    cfg['public_input_only'] = bool(args.public_root)
    run = Path(args.run)
    assert read_json(run / 'run_metadata.json')['status'] == 'passed'
    start = time.monotonic()
    status = dict(status='running', started_utc=now(), dataset=args.dataset, method=args.method,
                  seed=args.seed, metrics_release_dp=False, completed_iterations=[])
    save_json(run / 'evaluation_pipeline_status.json', status)
    rows = []
    try:
        snapshots = [] if args.method == 'aim_only' else cfg['checkpoints'][args.dataset]
        for iteration in snapshots:
            folder = run / f'checkpoints/iter{iteration:03d}'
            row = evaluate_folder(args.dataset, folder, data_folder, cfg, iteration)
            row.update(dataset=args.dataset, method=args.method, seed=args.seed, epsilon=cfg['total_epsilon'])
            rows.append(row)
            status['completed_iterations'].append(iteration)
            save_json(run / 'evaluation_pipeline_status.json', status)
        if args.method == 'aim_only':
            final = evaluate_folder(args.dataset, run, data_folder, cfg, None)
            final.update(dataset=args.dataset, method=args.method, seed=args.seed, epsilon=cfg['total_epsilon'])
            rows.append(final)
        else:
            # Reuse the final snapshot scores: its exact synthetic bytes equal the official final output.
            final = rows[-1]
            assert final['iteration'] == cfg['tabpe']['iterations']
            assert sha(run / 'synthetic.csv') == final['synthetic_sha256']
        pd.DataFrame(rows).to_csv(run / 'trajectory.csv', index=False)
        save_json(run / 'final_evaluation_summary.json', final)
        meta = read_json(run / 'run_metadata.json')
        if args.method == 'vanilla' and not args.public_root:
            source = cfg['vanilla_reference_sources'][args.dataset][str(args.seed)]
            assert sha(source['path']) == source['sha256']
            assert sha(run / 'synthetic.csv') == source['sha256'], 'Vanilla output differs from frozen EXP-026 baseline'
            save_json(run / 'vanilla_equivalence.json', dict(passed=True, source=source,
                      final_sha256=sha(run / 'synthetic.csv'), callbacks_changed_generation=False))
        verify_sources()
        status.update(status='passed', finished_utc=now(), elapsed_seconds=time.monotonic() - start,
                      snapshots_evaluated=len(rows), source_inputs_unchanged=True)
    except BaseException as exc:
        status.update(status='failed', error=repr(exc), finished_utc=now(), elapsed_seconds=time.monotonic() - start)
        traceback.print_exc()
        raise
    finally:
        save_json(run / 'evaluation_pipeline_status.json', status)
        print(status, flush=True)


if __name__ == '__main__':
    main()
