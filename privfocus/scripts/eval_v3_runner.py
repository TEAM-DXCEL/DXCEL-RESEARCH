"""eval_v3 runner: v3.4 evaluation (+ EXP-104 common-N MIA) of pre-checked synthetic CSVs into one output folder.

Imported only after eval_v3.py has configured the device. Metric code is the frozen EXP-103/EXP-104 code, unchanged:
  main step     exp103_common.evaluate_one   legacy evaluator, rank WD, Spearman, BILL TVD, MIA (release), C2ST, XGB, RF v3
  official_wsd  exp103_official_wsd.job      Tab-PE official WSD 1/2/3-way (seed 42, n=1,000)
  rf_common_n   exp103_rf_common_n.job       RF at the common N (v3.4)
  mia_common_n  exp104_v3_paper_aligned.mia_common_n   MIA with the reference reduced to the common-N draws
Only the module-level output paths are re-pointed to --out (bind)."""
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp104_v3_paper_aligned as E  # noqa: E402  (imports the frozen exp103_common and re-points its paths)
import exp103_official_wsd as W  # noqa: E402
import exp103_rf_common_n as R  # noqa: E402
import exp103_aggregate as A  # noqa: E402
import exp104_report as T  # noqa: E402  (row definitions and table rendering, display only)
import eval_v3_checks as K  # noqa: E402

X, C = E.X, E.C
VERSION = 'eval_v3 1.0'
PROTOCOL_LABEL = 'v3.4 (EXP-099 v3.0 동결 + v3.1–v3.4, EXP-103) + 공통 N MIA (EXP-104 추가 항목)'
PIPELINE_RULES = {
    'value_format': 'decoded only: restored real values / original category strings (declared by the user or manifest)',
    'numeric_columns': 'finite real numbers inside the schema [min, max]; non-integers in schema int columns are '
                       'allowed and recorded (the frozen evaluator reads them as real numbers)',
    'categories': 'registered schema categories (incl. missing/unknown tokens), not only values observed in Train',
    'below_common_n': 'evaluated as in the frozen code (whole output, no subsampling) and marked '
                      '"공통 N 미충족"; such values are not common-N comparisons',
    'target_classes': 'both target classes required (pre-check)',
    'training_split': 'recorded_match / user_confirmed required; mismatch never overridable; unverified stops the run',
    'mia_common_n': 'EXP-104 addendum: attacks A1-A3 with the synthetic reference = each of the 5 common-N draws, '
                    'mean over draws, no bootstrap interval',
}


def bind(out):
    """Point every frozen module's output path into this run's folder (nothing is written elsewhere)."""
    X.OUT, X.FREEZE, X.RUNS = out, out / 'protocol', out / 'runs'
    R.OUT = out / 'rf_common_n'
    W.OUT = out / 'official_wsd'


def prepare(out):
    (out / 'protocol').mkdir(parents=True)
    for src in (K.PROTOCOL_FILE, K.PROTOCOL_CHANGES):
        shutil.copy2(src, out / 'protocol' / src.name)
    assert K.sha(out / 'protocol/protocol_v3.0.json') == K.PROTOCOL_SHA
    C.save(out / 'protocol/eval_v3_rules.json', dict(version=VERSION, protocol=PROTOCOL_LABEL, rules=PIPELINE_RULES,
                                                     exp104_addendum=E.ADDENDUM['mia_common_n']))
    for d in ('runs', 'reference', 'rf_common_n/predictions'):
        (out / d).mkdir(parents=True, exist_ok=True)


def _nice():
    cur = os.nice(0)
    if cur < 10:
        os.nice(10 - cur)


def _step(steps, name, fn):
    t = time.monotonic()
    try:
        value = fn()
        steps[name] = dict(status='passed', seconds=round(time.monotonic() - t, 1))
        return value
    except Exception:
        steps[name] = dict(status='failed', seconds=round(time.monotonic() - t, 1),
                           error=traceback.format_exc().strip().splitlines()[-1], traceback=traceback.format_exc())
        return None


def n_status(rows, N):
    if rows > N:
        return dict(code='above', text=f'공통 N={N:,} 충족 (실제 N={rows:,}, 5회 추출)')
    if rows == N:
        return dict(code='equal', text=f'공통 N={N:,} 충족 (실제 N={rows:,}, 추출 없이 전체)')
    return dict(code='below', text=f'목표 N={N:,} / 실제 N={rows:,} / 공통 N 미충족 (전체 {rows:,}행으로 평가)')


def run_output(item):
    """All four steps for one output; each step's failure is recorded separately."""
    _nice()
    folder = X.RUNS / item['id']
    folder.mkdir(parents=True)
    P = X.protocol()
    D = X.Data(item['dataset'], P)
    N = X.COMMON_N[item['dataset']]
    E_ = P['exp103_freeze_clarifications']
    idx = X.common_draws(item['rows'], N, P['seeds']['common_n'], E_['common_n_draws'])
    np.savez_compressed(folder / 'common_n_indices.npz',
                        **{f'draw{d}': (np.arange(item['rows']) if i is None or isinstance(i, str) else i)
                           for d, i in enumerate(idx)})
    steps, res = {}, dict(id=item['id'], label=item['label'], dataset=item['dataset'], seed=item.get('seed'),
                          path=item['path'], sha256=item['sha256'], rows=item['rows'],
                          n_status=n_status(item['rows'], N))
    main = _step(steps, 'main', lambda: X.evaluate_one(item, D, P, folder))
    if main is not None:
        res['main'] = main
        C.save(folder / 'result.json', main)   # exp103_rf_common_n reads rf_v3 from here for outputs already at N
    res['mia_common_n'] = _step(steps, 'mia_common_n', lambda: E.mia_common_n(item, D, P))
    rows = _step(steps, 'official_wsd', lambda: W.job(('output', item, [42])))
    res['official_wsd'] = None if rows is None else {f"wsd{r['degree']}": r['wsd'] for r in rows}
    if main is None and item['rows'] == N:
        steps['rf_common_n'] = dict(status='not_computed', reason='출력이 공통 N과 같아 main 단계의 rf_v3를 쓰는데 main이 실패함')
        res['rf_common_n'] = None
    else:
        res['rf_common_n'] = _step(steps, 'rf_common_n', lambda: R.job(('output', item)))
    res['steps'] = steps
    res['not_applicable'] = {} if item['dataset'] == 'default_credit' else {'bill': 'BILL 인접 변화 TVD는 Default 전용'}
    res['finished_utc'] = X.now()
    C.save(folder / 'result.json', res)
    return item['id'], {k: v['status'] for k, v in steps.items()}


def run_reference(dataset):
    """Same-N real baselines and Train-vs-Holdout references for reading the table (deterministic)."""
    _nice()
    folder = X.OUT / 'reference' / dataset
    folder.mkdir(parents=True)
    P = X.protocol()
    D = X.Data(dataset, P)
    steps, res = {}, dict(dataset=dataset)
    res['real'] = _step(steps, 'real_baseline', lambda: X.evaluate_real(dataset, D, P, folder))
    res['rf_common_n'] = _step(steps, 'rf_common_n', lambda: R.job(('real', dict(dataset=dataset))))
    rows = _step(steps, 'official_wsd', lambda: W.job(('baseline', dict(dataset=dataset), [42])))
    res['official_wsd'] = None if rows is None else {f"wsd{r['degree']}": r['wsd'] for r in rows}
    res['steps'] = steps
    C.save(folder / 'result.json', res)
    return f'reference/{dataset}', {k: v['status'] for k, v in steps.items()}


def _job(spec):
    kind, arg = spec
    try:
        return run_output(arg) if kind == 'output' else run_reference(arg)
    except Exception:
        return (arg['id'] if kind == 'output' else f'reference/{arg}'), {'job': 'failed: ' + traceback.format_exc()}


def run(out, items, workers, reference=True):
    bind(out)
    prepare(out)
    specs = [('reference', d) for d in sorted({i['dataset'] for i in items})] if reference else []
    specs += [('output', i) for i in sorted(items, key=lambda i: -i['rows'])]
    status = dict(started_utc=X.now(), total=len(specs), jobs={})
    with mp.get_context('fork').Pool(min(workers, len(specs)), maxtasksperchild=4) as pool:
        for name, st in pool.imap_unordered(_job, specs):
            status['jobs'][name] = st
            C.save(out / 'run_status.json', status)
            print(X.now(), name, st, f"{len(status['jobs'])}/{len(specs)}", flush=True)
    status['finished_utc'] = X.now()
    C.save(out / 'run_status.json', status)
    return status


# ----------------------------------------------------------------------------------------------- summary

def flat(res):
    """One row of metric values (keys as in exp104_report) from a per-output result."""
    row = dict(id=res['id'], label=res['label'], dataset=res['dataset'], seed=res['seed'], rows=res['rows'],
               n_status=res['n_status']['code'])
    if res.get('main'):
        f = A.flat(res['main'])
        row.update(f)
        row.update(T.common_cols(pd.DataFrame([f])).iloc[0].to_dict())
    if res.get('mia_common_n'):
        row.update(T.mia_cn(res['mia_common_n']))
    if res.get('official_wsd'):
        row.update(res['official_wsd'])
    if res.get('rf_common_n'):
        r = pd.DataFrame(res['rf_common_n'])
        row.update(rf_cn=float(r.pr_auc.mean()), rf_cn_roc=float(r.roc_auc.mean()))
    return row


def summarize(out, items):
    results = [C.read(out / 'runs' / i['id'] / 'result.json') for i in items
               if (out / 'runs' / i['id'] / 'result.json').exists()]
    df = pd.DataFrame([flat(r) for r in results])
    df.to_csv(out / 'results.csv', index=False)
    # mark settings whose outputs are below the common N in every table header
    below = df.groupby('label').n_status.agg(lambda s: (s == 'below').all())
    df['label'] = [f'{l} [공통 N 미충족]' if below[l] else l for l in df.label]
    keys = list(dict.fromkeys(k for k, *_ in T.CORE + T.FULL_N + T.FULL_TABLE))
    rows = []
    for (lab, d), sub in df.groupby(['label', 'dataset'], sort=False):
        for k in keys:
            if k not in sub:
                continue
            v = sub[k].astype(float).dropna()
            if len(v):
                # one output -> value only; several outputs of one setting -> mean and sample SD over generation seeds
                rows.append(dict(label=lab, dataset=d, metric=k, n_outputs=len(v), mean=v.mean(),
                                 gen_seed_sd=v.std(ddof=1) if len(v) > 1 else np.nan))
    bs = pd.DataFrame(rows)
    refs = {}
    for d in sorted(set(df.dataset)):
        p = out / 'reference' / d / 'result.json'
        if p.exists():
            refs[d] = C.read(p)
            ref = refs[d]
            real = ref.get('real') or {}
            vals = dict(xgb_cn=real.get('xgb_common_n', {}).get('pr_auc'), xgb_full=real.get('xgb_full_trtr', {}).get('pr_auc'),
                        rf_full=real.get('rf_v3', {}).get('pr_auc'),
                        spear=real.get('relations_train_vs_holdout', {}).get('spearman_error'),
                        rf_cn=float(np.mean([r['pr_auc'] for r in ref['rf_common_n']])) if ref.get('rf_common_n') else None,
                        **(ref.get('official_wsd') or {}))
            bs = pd.concat([bs, pd.DataFrame([dict(label='실제 기준선 (참고)', dataset=d, metric=k, n_outputs=1, mean=v,
                                                   gen_seed_sd=np.nan) for k, v in vals.items() if v is not None])])
    bs.to_csv(out / 'summary_by_setting.csv', index=False)
    (out / 'summary.md').write_text(render(df, bs, results, refs), encoding='utf-8')
    return df


def resummarize(out):
    """Rebuild results.csv / summary.md of a finished run from its stored results (no metric is recomputed)."""
    out = Path(out).resolve()
    bind(out)
    return summarize(out, C.read(out / 'run_record.json')['outputs'])


def render(df, bs, results, refs):
    names = {'adult': 'Adult', 'default_credit': 'Default Credit'}
    rec = C.read(X.OUT / 'run_record.json')
    lines = [f'# v3 평가 요약 ({VERSION})', '',
             f"생성: {X.now()[:19]} UTC · 프로토콜: {PROTOCOL_LABEL} · 장치: {rec['device']['name']} · 출력 {len(results)}개", '',
             '값은 출력 하나면 그 값, 같은 label의 출력이 여러 개면 평균 ± 표본 SD(생성 seed 변동, ddof=1)다. '
             '"실제 기준선 (참고)" 열은 같은 N의 실제 Train(XGB·RF 공통 N은 5회 추출 평균), Train 전체(전체 N), '
             'Train↔Holdout(WD·Spearman, 평가 seed 42 한 번) 값이다. 색과 순위는 표시하지 않는다. '
             'MIA는 경험적 진단이며 DP 보장을 인증하지 않는다.', '']
    lines += ['## 1. 입력과 상태', '', '| id | label | dataset | 행 수 · 공통 N 상태 | 학습 분할 | 단계 |', '|---|---|---|---|---|---|']
    tr = {o['id']: o['train_split'] for o in rec['outputs']}
    for r in results:
        st = ', '.join(f"{k} {'✅' if v['status'] == 'passed' else '❌ ' + v.get('error', v.get('reason', ''))}"
                       for k, v in r['steps'].items())
        t = tr.get(r['id'], {})
        lines.append(f"| {r['id']} | {r['label']} | {r['dataset']} | {r['n_status']['text']} | "
                     f"{t.get('status')}{' · ' + t['train_input'] if t.get('train_input') else ''} | {st} |")
    below = [r['id'] for r in results if r['n_status']['code'] == 'below']
    if below:
        lines += ['', f"**공통 N 미충족:** {', '.join(below)}. 이 출력의 '공통 N' 행 값은 전체 출력으로 계산했으므로 공통 N 비교 결과로 취급하지 않는다."]
    for d in [d for d in ('adult', 'default_credit') if d in set(df.dataset)]:
        labels = list(dict.fromkeys(df[df.dataset == d].label)) + (['실제 기준선 (참고)'] if d in refs else [])
        lines += ['', f'## 2. {names[d]} — 핵심 지표 (공통 N)', '', T.table(bs, d, labels, T.CORE, False), '',
                  f'## 3. {names[d]} — 전체 N (별도, 생성량 효과가 섞임)', '', T.table(bs, d, labels, T.FULL_N, False), '',
                  f'## 4. {names[d]} — 전체 지표 (보조 지표 포함)', '', T.table(bs, d, labels, T.FULL_TABLE, False)]
    fails = [(r['id'], k, v) for r in results for k, v in r['steps'].items() if v['status'] != 'passed']
    na = [(r['id'], k, v) for r in results for k, v in r.get('not_applicable', {}).items()]
    lines += ['', '## 5. 실패·미계산 지표', '', '**실패·미계산**', '']
    lines += [f"- {i} · {k}: {v['status']} — {v.get('error') or v.get('reason')}" for i, k, v in fails] or ['- 없음']
    lines += ['', '**해당 없음** (지표가 그 데이터셋에 정의되지 않음)', '']
    lines += [f'- {i} · {k}: {v}' for i, k, v in na] or ['- 없음']
    lines += ['', '자세한 값: `results.csv`(출력별), `runs/<id>/result.json`(원자료), 기록: `run_record.json`.']
    return '\n'.join(lines) + '\n'
