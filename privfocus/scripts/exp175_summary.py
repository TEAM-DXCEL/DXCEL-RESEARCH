"""EXP-175 summary: the registered Q1-Q4 comparisons (protocol.json `verdict`), with the EXP-149 cell / verdict functions.

Reads saved flat_metrics.json only. Cells: F_RAG, F_NOLATE (EXP-175), FULL (EXP-170), PT32 (EXP-149), each PT_UNIF and PT_MID.
  --self-test  uses FULL in place of both new conditions (checks the code path; writes tests/summary_selftest)
Writes summary/ (exist_ok=False): per_run.csv, mean_sd.csv, contrasts.csv, mechanism.csv, verdict.json, report.md.
"""
import argparse
import json
import numpy as np
import pandas as pd
import exp175_common as K
import exp149_summary as S

KEYS = list(S.KEYS) + ['wsd2']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--self-test', action='store_true'); a = ap.parse_args()
    out = K.RESULT / ('tests/summary_selftest' if a.self_test else 'summary'); out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(175000); rows, mech = [], []
    src = {'FULL': lambda d, arm, r: K.E170 / 'evaluation' / d / arm / f'rep{r}' / 'flat_metrics.json',
           'PT32': lambda d, arm, r: K.E149 / 'evaluation' / d / arm / f'rep{r}' / 'flat_metrics.json'}
    for c in K.CONDITIONS:
        src[c] = src['FULL'] if a.self_test else (lambda d, arm, r, c=c: K.eval_dir(c, d, arm, r) / 'flat_metrics.json')
    for ds in K.DATASETS:
        for cell, fp in src.items():
            for arm in K.ARMS:
                for r in range(5):
                    f = K.read(fp(ds, arm, r)); rows.append(dict(dataset=ds, cell=cell, decoder=arm, rep=r, **{k: f.get(k) for k in KEYS}))
        if not a.self_test:
            for c in K.CONDITIONS:
                for r in range(5):
                    chk = K.read(K.run_dir(c, ds, 'PT_UNIF', r) / 'ablation_check.json')
                    mech.append(dict(dataset=ds, condition=c, rep=r, rounds=chk['rounds'], measurements=chk['measurements'], candidates=chk['candidates'],
                                     late_measured=len(chk['late_pairs']), late_skipped=len(chk['skipped_model_size']), rho_unspent=chk['rho_unspent'],
                                     epsilon_upper=chk['epsilon_upper']))
    df = pd.DataFrame(rows); df.to_csv(out / 'per_run.csv', index=False)
    df.groupby(['dataset', 'decoder', 'cell'])[KEYS].agg(['mean', 'std']).to_csv(out / 'mean_sd.csv')
    if mech: pd.DataFrame(mech).to_csv(out / 'mechanism.csv', index=False)
    get = lambda ds, cell, dec, k: df[(df.dataset == ds) & (df.cell == cell) & (df.decoder == dec)].sort_values('rep')[k].astype(float).tolist()
    keys = lambda ds: ('xgb_rmse' if ds == 'california_housing' else 'xgb_cn', 'wsd3', 'spear')
    plan = [('Q1', 'F_RAG', 'FULL'), ('Q2', 'F_NOLATE', 'F_RAG'), ('Q3', 'F_NOLATE', 'FULL'), ('Q4a', 'F_RAG', 'PT32'), ('Q4b', 'F_NOLATE', 'PT32')]
    comp, crow = {}, []
    for dec in K.ARMS:
        for q, x, y in plan:
            cs = {}
            for ds in K.DATASETS:
                for k in keys(ds):
                    v = S.cell(get(ds, x, dec, k), get(ds, y, dec, k), k, rng); cs[f'{ds}|{k}'] = v
                    crow.append(dict(question=q, decoder=dec, a=x, b=y, dataset=ds, metric=k, **v))
            comp[f'{q} {x} vs {y} ({dec})'] = dict(S.verdict(list(cs.values())), cells=cs)
    pd.DataFrame(crow).to_csv(out / 'contrasts.csv', index=False)
    lab = lambda q: next(v for k, v in comp.items() if k.startswith(q + ' ') and k.endswith('(PT_UNIF)'))
    q1, q2, q3 = lab('Q1'), lab('Q2'), lab('Q3')
    adopt = lambda v: v['label'] == 'R1' or (v['label'] == 'R2' and v['worse'] <= 2)
    late = 'drop LATE' if q2['label'] == 'R1' else 'keep LATE' if q2['label'] == 'R3' else 'not decided (R2): user decision'
    decision = dict(Q1_adopt_F_RAG_over_FULL=adopt(q1), Q3_adopt_F_NOLATE_over_FULL=adopt(q3), Q2_LATE=late,
                    final=('FULL' if not adopt(q1) and not adopt(q3) else
                           'F_NOLATE' if late == 'drop LATE' and adopt(q3) else
                           'F_RAG' if late == 'keep LATE' and adopt(q1) else
                           'F_RAG' if adopt(q1) and not adopt(q3) else
                           'F_NOLATE' if adopt(q3) and not adopt(q1) else
                           'user decision (F_RAG or F_NOLATE)'))
    res = dict(labels={k: f"{v['better']}/{v['worse']}/{v['indistinct']} {v['label']}" for k, v in comp.items()}, decision=decision, comparisons=comp,
               rules=K.read(K.PROTOCOL)['verdict'], self_test=a.self_test, created_kst=K.now(),
               wording='rules fixed before the private runs; labels are not significance claims; joint release of outputs is not a single epsilon 1')
    K.save(out / 'verdict.json', res)
    m = df[df.decoder == 'PT_UNIF'].groupby(['dataset', 'cell'])[['xgb_cn', 'xgb_rmse', 'wsd1', 'wsd3', 'spear', 'mia_cn_max']].mean()
    md = ['# EXP-175 요약 (PT_UNIF 주 비교)', '', f'생성 {K.now()} KST. 사전 등록 규칙(protocol.json verdict). 이름표는 유의성 주장이 아님.', '',
          '| 비교 | 좋음/나쁨/구분 안 됨 | 이름표 |', '|---|---|---|']
    md += [f"| {k} | {v['better']}/{v['worse']}/{v['indistinct']} | {v['label']} |" for k, v in comp.items()]
    md += ['', '판정: `' + json.dumps(decision, ensure_ascii=False) + '`', '', '## 5회 평균 (PT_UNIF)', '', '```', m.round(4).to_string(), '```']
    (out / 'report.md').write_text('\n'.join(md) + '\n')
    if a.self_test: K.save(K.RESULT / 'tests/summary_selftest.json', dict(passed=all(v['worse'] == 0 and v['better'] == 0 for k, v in comp.items()
                                                                                   if 'F_NOLATE vs F_RAG' in k), labels=res['labels'], finished_kst=K.now()))
    print(json.dumps(dict(labels=res['labels'], decision=decision), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
