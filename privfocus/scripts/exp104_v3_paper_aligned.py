"""EXP-104: frozen v3.4 evaluation of the 24 baseline_pipeline_v1 paper_aligned outputs.

EXP-103 code is reused unchanged from 진원규/EXP-103_v3_reevaluation/scripts: only exp103_common's module-level paths
(ROOT, OUT, FREEZE, RUNS) are re-pointed here before any job runs (exp103_common.ROOT is a path on the other server).
The v3.0 protocol file is the EXP-103 frozen copy (sha checked); v3.1-v3.4 are applied as recorded in EXP-103.

EXP-104 addendum (written by --freeze before any v3 metric is computed on these outputs): MIA at the common N, i.e. the
v3 attacks A1-A3 with the synthetic reference reduced to the same 5 common-N draws as XGB common N; the full-output
MIA (v3.0 rule) is kept as the release-level value.

  --freeze      write results/exp104_v3_paper_aligned/freeze/ (protocol copy, addendum, 24-output manifest, sha record)
  --run         real baselines + 24 outputs: v3.0 per-output evaluation + common-N MIA (workers = protocol limit)
  --wsd         v3.3 Tab-PE official WSD (exp103_official_wsd, seed 42) on the manifest + Train-vs-Holdout baseline
  --rf          v3.4 RF at common N (exp103_rf_common_n) on the manifest + real baseline
Aggregation and report tables are in exp104_report.py (display only, not frozen)."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''   # POT imports torch; keep every worker off the shared GPUs
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP103 = ROOT / '진원규/EXP-103_v3_reevaluation'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(EXP103 / 'scripts'))
import exp103_common as X  # noqa: E402

OUT = ROOT / 'results/exp104_v3_paper_aligned'
X.ROOT, X.OUT, X.FREEZE, X.RUNS = ROOT, OUT, OUT / 'freeze', OUT / 'runs'
C = X.C

EXP103_PROTOCOL_SHA = 'f161814a699775780cf9dbd02d8ce90a72948e5a6351687b095bf96e7e237e51'
EXP103_COMMON_SHA = '868588d41bbf704b74bcb9cac4d8a0234e6b3a59187e409859fe3c33668a849a'
CODE = ['진원규/EXP-103_v3_reevaluation/scripts/exp103_common.py',
        '진원규/EXP-103_v3_reevaluation/scripts/exp103_official_wsd.py',
        '진원규/EXP-103_v3_reevaluation/scripts/exp103_rf_common_n.py',
        'scripts/exp104_v3_paper_aligned.py', 'scripts/exp099_common.py', 'scripts/exp074_common.py',
        'scripts/evaluate_exp027_job.py', 'scripts/evaluate_exp026_run.py', 'scripts/evaluate_exp026_batch.py',
        'scripts/exp085_common.py', 'scripts/exp085_diagnose.py', 'scripts/exp095_common.py',
        'third_party/DPSDA/pe/callback/tabular/compute_wsd.py']
SOURCE = 'results/baseline_pipeline_v1/paper_aligned'
SIZE = {'adult': 40000, 'default_credit': 24000}
# model -> (group, id key, label). Tab-PE is kept out of the main comparison until the __UNKNOWN__ cause is settled.
MODELS = {'aim': ('paper_aligned', 'AIM_pa', 'AIM (paper_aligned)', 'eps1.0'),
          'privpgd': ('paper_aligned', 'PrivPGD_pa', 'PrivPGD (paper_aligned)', 'eps1.0'),
          'tabdiff': ('paper_aligned', 'TabDiff_bigN', 'TabDiff (EXP-067 큰 N 출력)', 'non_dp'),
          'tabpe': ('paper_aligned_excluded', 'TabPE_pa', 'Tab-PE (paper_aligned)', 'eps1.0')}

ADDENDUM = {
    'experiment': 'EXP-104',
    'base_protocol': 'EXP-099 v3.0 as frozen by EXP-103 (protocol_v3.0.json, sha ' + EXP103_PROTOCOL_SHA + ')',
    'applied_changes': 'EXP-103 protocol_changes.json v3.1-v3.4 (copied): colour rule and core table (reporting), '
                       'v3.3 Tab-PE official WSD as primary WD, v3.4 RF at common N',
    'targets': '24 baseline_pipeline_v1 paper_aligned outputs (target_manifest.json); no EXP-103 target re-evaluated',
    'mia_common_n': {
        'decision': 'user 2026-10-17: report MIA both at release level (full output, v3.0 rule) and at the common N',
        'rule': 'for each common-N draw d of exp103_common.common_draws(|S|, N, seeds.common_n, 5) the synthetic '
                'reference is S[idx_d]; attacks A1-A3 (exp099_common.attack_scores) with the fixed v3 queries; '
                'per-draw AUC / TPR det / TPR rand / max AUC; reported value = mean over the 5 draws; '
                'no bootstrap interval for the common-N variant',
    },
    'groups': {'paper_aligned': 'main comparison rows added beside the EXP-103 baselines (not replacing them)',
               'paper_aligned_excluded': 'Tab-PE paper_aligned, evaluated but excluded from the main comparison '
                                         'until the __UNKNOWN__ cause is settled (user decision 2b)'},
    'labels': {'tabdiff': 'TabDiff (EXP-067 큰 N 출력): same EXP-067 model/sampling stream, first 2,000/2,400 rows '
                          'identical to EXP-067 outputs'},
    'paired_ci': 'none pre-specified for EXP-104 (descriptive comparison only)',
    'resources': 'run/wsd/rf steps may run concurrently, each with workers <= protocol resources.workers_max, '
                 '1 thread per worker, nice 10, CUDA_VISIBLE_DEVICES empty',
    'written_before_results': 'v3 metrics of these 24 outputs not computed or seen at freeze time; their legacy/v2 '
                              'values (결과표(new)/4개_baseline_Adult_Default_비교.md) were already known',
}


def git_state():
    head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--', *CODE], capture_output=True,
                           text=True).stdout.splitlines()
    return dict(git_head=head, uncommitted_or_untracked=dirty)


def build_manifest():
    outputs = []
    for model, (group, key, label, eps) in MODELS.items():
        for dataset, n in SIZE.items():
            for seed in (0, 1, 2):
                folder = f'{SOURCE}/{model}/{dataset}/n{n}/{eps}/seed{seed}'
                meta = C.read(ROOT / folder / 'run_metadata.json')
                path = ROOT / folder / 'synthetic.csv'
                assert meta['status'] == 'passed' and meta['output_n'] == n and meta['seed'] == seed
                assert X.sha(path) == meta['synthetic_sha256'], 'synthetic.csv differs from its run_metadata: ' + folder
                outputs.append(dict(group=group, label=label, model=model, dataset=dataset, seed=seed,
                                    path=f'{folder}/synthetic.csv', sha256=meta['synthetic_sha256'], rows=n,
                                    profile=meta['profile'], formal_dp=meta['formal_dp'],
                                    id=f'{group}/{dataset}/{key}/seed{seed}'))
    return dict(created_utc=X.now(), count=len(outputs), source=SOURCE, outputs=outputs)


def freeze():
    F = X.FREEZE
    if (F / 'freeze_record.json').exists():
        raise SystemExit('already frozen: ' + str(F))
    F.mkdir(parents=True, exist_ok=True)
    src = EXP103 / 'results/freeze'
    assert X.sha(src / 'protocol_v3.0.json') == EXP103_PROTOCOL_SHA
    assert X.sha(EXP103 / 'scripts/exp103_common.py') == EXP103_COMMON_SHA, 'exp103_common.py changed'
    for name in ('protocol_v3.0.json', 'protocol_changes.json'):
        shutil.copy2(src / name, F / name)
    C.save(F / 'exp104_addendum.json', ADDENDUM)
    C.save(F / 'target_manifest.json', build_manifest())
    rec103 = C.read(src / 'freeze_record.json')
    inputs = {p: X.sha(ROOT / p) for p in rec103['inputs_sha256']}
    assert inputs == rec103['inputs_sha256'], 'evaluation inputs differ from EXP-103'
    import importlib.metadata as md
    env = dict(python=sys.executable, **{k: md.version(k) for k in ('numpy', 'pandas', 'scikit-learn', 'xgboost',
                                                                     'POT', 'scipy')})
    C.save(F / 'freeze_record.json', dict(
        frozen_utc=X.now(), experiment='EXP-104', protocol_sha256=X.sha(F / 'protocol_v3.0.json'),
        protocol_changes_sha256=X.sha(F / 'protocol_changes.json'), addendum_sha256=X.sha(F / 'exp104_addendum.json'),
        target_manifest_sha256=X.sha(F / 'target_manifest.json'),
        code=dict(git_state(), sha256={p: X.sha(ROOT / p) for p in CODE}), inputs_sha256=inputs, environment=env))
    print('frozen', F)


def check_frozen():
    rec = C.read(X.FREEZE / 'freeze_record.json')
    assert X.sha(X.FREEZE / 'protocol_v3.0.json') == rec['protocol_sha256'] == EXP103_PROTOCOL_SHA
    assert X.sha(X.FREEZE / 'exp104_addendum.json') == rec['addendum_sha256'], 'addendum changed after freeze'
    assert X.sha(X.FREEZE / 'target_manifest.json') == rec['target_manifest_sha256'], 'manifest changed after freeze'
    for p, h in rec['code']['sha256'].items():
        assert X.sha(ROOT / p) == h, 'evaluation code changed after freeze: ' + p
    return rec


def read_output(item, schema):
    path = X.local(item['path'])
    assert X.sha(path) == item['sha256']
    return pd.read_csv(path, dtype={c: str for c, f in schema['fields'].items() if f['type'] == 'cat'},
                       keep_default_na=False)[schema['columns']]


def mia_common_n(item, D, P):
    """EXP-104 addendum: v3 attacks with the synthetic reference reduced to each common-N draw."""
    synth = read_output(item, D.schema)
    N = X.COMMON_N[D.dataset]
    idx_list = X.common_draws(len(synth), N, P['seeds']['common_n'], P['exp103_freeze_clarifications']['common_n_draws'])
    draws = []
    for d, idx in enumerate(idx_list):
        ref = synth if idx is None or isinstance(idx, str) else synth.iloc[idx].reset_index(drop=True)
        scores, truth, _ = C.attack_scores(ref, D.q, D.schema, n_jobs=1)
        draws.append(dict(C.attack_metrics(scores, truth), draw=d, n=len(ref)))
    out = dict(N=N, draws=draws, max_auc=float(np.mean([r['max_auc'] for r in draws])))
    for a in ('A1', 'A2', 'A3'):
        for k in ('auc', 'tpr1_det', 'tpr1_rand'):
            out[f'{a}_{k}'] = float(np.mean([r[a][k] for r in draws]))
    return out


_CACHE = {}


def job(spec):
    cur = os.nice(0)
    if cur < 10:
        os.nice(10 - cur)
    kind, item = spec
    folder = X.RUNS / (item['id'] if kind == 'output' else f"real_baseline/{item['dataset']}")
    if (folder / 'result.json').exists():
        return item.get('id', kind), 'skipped', 0.
    t = time.monotonic()
    try:
        rec = check_frozen()
        P = X.protocol()
        folder.mkdir(parents=True, exist_ok=True)
        if item['dataset'] not in _CACHE:
            _CACHE[item['dataset']] = X.Data(item['dataset'], P)
        D = _CACHE[item['dataset']]
        if kind == 'output':
            res = X.evaluate_one(item, D, P, folder)
            t2 = time.monotonic()
            res['mia_common_n'] = mia_common_n(item, D, P)
            res['timing_seconds']['mia_common_n'] = time.monotonic() - t2
        else:
            res = X.evaluate_real(item['dataset'], D, P, folder)
        res['protocol_sha256'] = rec['protocol_sha256']
        res['addendum_sha256'] = rec['addendum_sha256']
        C.save(folder / 'result.json', res)
        return item.get('id', kind), 'passed', time.monotonic() - t
    except Exception:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'error.txt').write_text(traceback.format_exc())
        return item.get('id', kind), 'failed', time.monotonic() - t


def run():
    check_frozen()
    P = X.protocol()
    items = sorted(X.manifest()['outputs'], key=lambda i: i['dataset'] != 'default_credit')   # Default is slower
    specs = [('real', dict(dataset=d)) for d in ('default_credit', 'adult')] + [('output', i) for i in items]
    status = dict(started_utc=X.now(), total=len(specs), jobs={})
    with mp.get_context('fork').Pool(P['resources']['workers_max'], maxtasksperchild=8) as pool:
        for name, st, sec in pool.imap_unordered(job, specs):
            status['jobs'][name] = dict(status=st, seconds=round(sec, 1), at=X.now())
            status['done'] = sum(v['status'] in ('passed', 'skipped') for v in status['jobs'].values())
            status['failed'] = sum(v['status'] == 'failed' for v in status['jobs'].values())
            C.save(OUT / 'run_status.json', status)
            print(X.now(), st, name, f'{sec:.0f}s', f"{status['done']}/{len(specs)}", flush=True)
    status['finished_utc'] = X.now()
    C.save(OUT / 'run_status.json', status)


def wsd():
    check_frozen()
    import exp103_official_wsd as W
    sys.argv = [sys.argv[0], '--seeds', '42', '--workers', str(X.protocol()['resources']['workers_max'])]
    W.main()


def rf():
    check_frozen()
    import exp103_rf_common_n as R
    R.main()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for flag in ('--freeze', '--run', '--wsd', '--rf'):
        g.add_argument(flag, action='store_true')
    a = ap.parse_args()
    if a.freeze:
        freeze()
    elif a.run:
        run()
    elif a.wsd:
        wsd()
    else:
        rf()
