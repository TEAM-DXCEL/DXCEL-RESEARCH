"""EXP-104 aggregation and report (display only; no model fitting, not part of the frozen evaluation code).

Reads results/exp104_v3_paper_aligned/{runs,official_wsd,rf_common_n} and, for the existing v3 baselines, the EXP-103
summaries in 진원규/EXP-103_v3_reevaluation/results. Writes
  results/exp104_v3_paper_aligned/summary/{per_output.csv, by_setting.csv, checks.json}
  결과표(new)/4개_baseline_v3_평가.md            baselines only
  결과표(new)/기준선_개선방법_v3_통합비교.md       baselines + EXP-103 improvement settings (integrated)
Colour rule (EXP-103 v3.1 without the blue tier, since every column is a baseline): red = best unrounded seed mean among
the main-comparison columns; ties all red. Tab-PE paper_aligned is shown in its own block (EXP-104 decision 2b)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp104_v3_paper_aligned as E  # noqa: E402  (re-points exp103_common paths)

X, C, OUT = E.X, E.C, E.OUT
import exp103_aggregate as A  # noqa: E402

R103 = E.EXP103 / 'results'
S = OUT / 'summary'
DOC = E.ROOT / '결과표(new)/4개_baseline_v3_평가.md'
OLD = {'Tab-PE': 'Tab-PE (EXP-102)', 'AIM': 'AIM (EXP-102)', 'PrivPGD': 'PrivPGD (EXP-037)', 'TabDiff': 'TabDiff (EXP-067)'}
MAIN = ['Tab-PE (EXP-102)', 'AIM (EXP-102)', 'PrivPGD (EXP-037)', 'TabDiff (EXP-067)',
        'AIM (paper_aligned)', 'PrivPGD (paper_aligned)', 'TabDiff (EXP-067 큰 N 출력)']
# integrated table: EXP-103 improvement settings under the column names of 결과표/DP_7개방법_대표설정_비교.md
IMPROVED = {'C0': 'AIM · 개선 C0', 'DPA': 'AIM · C0 최대 생성량 + DPA', 'C0max': 'AIM · C0 최대 생성량',
            'CAL': '국소 생성 · 방향성+DP 보정', 'T': 'AIM · 3-way T', 'Tmid': 'AIM · T 중간 생성량', 'A': '상호작용 · A'}
DP_BASE = ['Tab-PE (EXP-102)', 'AIM (EXP-102)', 'PrivPGD (EXP-037)', 'AIM (paper_aligned)', 'PrivPGD (paper_aligned)']
ALL = DP_BASE + list(IMPROVED.values()) + ['TabDiff (EXP-067)', 'TabDiff (EXP-067 큰 N 출력)']
DOC2 = E.ROOT / '결과표(new)/기준선_개선방법_v3_통합비교.md'
EXCLUDED = ['Tab-PE (paper_aligned)']
# key, row name, direction (high / low / half), percent format
CORE = [('mia_full_max', 'MIA 최대 AUC →0.5 (Privacy; 공개본 = 전체 출력 참조)', 'half', False),
        ('mia_cn_max', 'MIA 최대 AUC →0.5 (Privacy; 공통 N 참조, 5회 평균)', 'half', False),
        ('mia_full_a2', 'MIA A2 무작위화 TPR@FPR 1% ↓ (Privacy; 공개본)', 'low', True),
        ('mia_cn_a2', 'MIA A2 무작위화 TPR@FPR 1% ↓ (Privacy; 공통 N)', 'low', True),
        ('xgb_cn', 'XGB PR-AUC ↑ (Utility; 공통 N)', 'high', False),
        ('rf_cn', 'RF PR-AUC ↑ (Utility; 공통 N, v3 leaf)', 'high', False),
        ('wsd1', '1-way WD ↓ (Fidelity; Tab-PE 공식)', 'low', False),
        ('wsd3', '3-way WD ↓ (Fidelity; Tab-PE 공식)', 'low', False),
        ('spear', 'Spearman 오차 ↓ (Fidelity; 수치 관계)', 'low', False),
        ('bill', 'BILL 인접 변화 TVD ↓ (Fidelity; Default 도메인)', 'low', False),
        ('c2st_cat', 'C2ST 범주만 →0.5 (Fidelity; 참고)', 'half', False)]
FULL_N = [('xgb_full', 'XGB PR-AUC ↑ (Utility; 전체 N)', 'high', False),
          ('rf_full', 'RF PR-AUC ↑ (Utility; 전체 N, v3 leaf)', 'high', False)]
EXTRA = [('wsd2', '2-way WD ↓ (Tab-PE 공식)', 'low', False),
         ('V_wd1', '1-way 순위 변환 WD ↓', 'low', False), ('V_wd2', '2-way 순위 변환 WD ↓', 'low', False),
         ('V_wd3', '3-way 순위 변환 WD ↓', 'low', False), ('V_wd5', '5-way 순위 변환 WD ↓', 'low', False),
         ('c2st_orig', 'C2ST 원본 →0.5 (참고)', 'half', False), ('c2st_num', 'C2ST 수치만 →0.5 (참고)', 'half', False),
         ('mia_full_a1', 'MIA A1 AUC →0.5 (공개본)', 'half', False), ('mia_full_a2auc', 'MIA A2 AUC →0.5 (공개본)', 'half', False),
         ('mia_full_a3', 'MIA A3 AUC →0.5 (공개본)', 'half', False), ('mia_cn_a1', 'MIA A1 AUC →0.5 (공통 N)', 'half', False),
         ('mia_cn_a2auc', 'MIA A2 AUC →0.5 (공통 N)', 'half', False), ('mia_cn_a3', 'MIA A3 AUC →0.5 (공통 N)', 'half', False),
         ('xgb_cn_roc', 'XGB ROC-AUC ↑ (공통 N)', 'high', False), ('rf_cn_roc', 'RF ROC-AUC ↑ (공통 N)', 'high', False),
         ('xgb_full_roc', 'XGB ROC-AUC ↑ (전체 N)', 'high', False)]
# integrated table appendix: every v3 metric, in the row order of the EXP-103 full table (+ common-N MIA rows)
FULL_TABLE = [('mia_full_a1', 'MIA A1 AUC →0.5 (Privacy; 공개 범위 NN, 공개본)', 'half', False),
              ('mia_full_a2auc', 'MIA A2 AUC →0.5 (Privacy; 합성 ECDF 순위 NN, 공개본)', 'half', False),
              ('mia_full_a3', 'MIA A3 AUC →0.5 (Privacy; 10-NN 밀도비, 검출력 낮음, 공개본)', 'half', False),
              ('mia_full_max', 'MIA 최대 AUC →0.5 (A1–A3, 기술 통계, 공개본)', 'half', False),
              ('mia_full_a1tpr', 'MIA A1 무작위화 TPR@FPR 1% ↓ (공개본)', 'low', True),
              ('mia_full_a2', 'MIA A2 무작위화 TPR@FPR 1% ↓ (공개본)', 'low', True),
              ('mia_cn_a1', 'MIA A1 AUC →0.5 (공통 N)', 'half', False),
              ('mia_cn_a2auc', 'MIA A2 AUC →0.5 (공통 N)', 'half', False),
              ('mia_cn_a3', 'MIA A3 AUC →0.5 (공통 N)', 'half', False),
              ('mia_cn_max', 'MIA 최대 AUC →0.5 (공통 N)', 'half', False),
              ('mia_cn_a1tpr', 'MIA A1 무작위화 TPR@FPR 1% ↓ (공통 N)', 'low', True),
              ('mia_cn_a2', 'MIA A2 무작위화 TPR@FPR 1% ↓ (공통 N)', 'low', True),
              ('xgb_cn', 'XGB PR-AUC ↑ (Utility; 공통 N)', 'high', False),
              ('xgb_cn_roc', 'XGB ROC-AUC ↑ (Utility; 공통 N)', 'high', False),
              ('xgb_full', 'XGB PR-AUC ↑ (Utility; 전체 N, v2_dense)', 'high', False),
              ('xgb_full_roc', 'XGB ROC-AUC ↑ (Utility; 전체 N, v2_dense)', 'high', False),
              ('rf_cn', 'RF PR-AUC ↑ (Utility; 공통 N, v3 leaf)', 'high', False),
              ('rf_cn_roc', 'RF ROC-AUC ↑ (Utility; 공통 N, v3 leaf)', 'high', False),
              ('rf_full', 'RF PR-AUC ↑ (Utility; 전체 N, v3 leaf)', 'high', False),
              ('rf_full_roc', 'RF ROC-AUC ↑ (Utility; 전체 N, v3 leaf)', 'high', False),
              ('wsd1', '1-way WD ↓ (Fidelity; Tab-PE 공식, 실제 min–max, n=1000)', 'low', False),
              ('wsd2', '2-way WD ↓ (Fidelity; Tab-PE 공식)', 'low', False),
              ('wsd3', '3-way WD ↓ (Fidelity; Tab-PE 공식)', 'low', False),
              ('V_wd1', '순위 변환 1-WD ↓ (보조; Train ECDF 순위, n=2000×15)', 'low', False),
              ('V_wd2', '순위 변환 2-WD ↓ (보조)', 'low', False),
              ('V_wd3', '순위 변환 3-WD ↓ (보조)', 'low', False),
              ('V_wd5', '순위 변환 5-WD ↓ (보조)', 'low', False),
              ('spear', 'Spearman 오차 ↓ (Fidelity; 수치 쌍 평균)', 'low', False),
              ('bill', 'BILL 인접 변화 TVD ↓ (Fidelity; EXP-095, Holdout 기준)', 'low', False),
              ('c2st_orig', 'C2ST 원본 →0.5 (참고; 5 seed)', 'half', False),
              ('c2st_cat', 'C2ST 범주만 →0.5 (참고)', 'half', False),
              ('c2st_num', 'C2ST 수치만 →0.5 (참고)', 'half', False)]
MIA_CN = ['mia_cn_max', 'mia_cn_a2', 'mia_cn_a1', 'mia_cn_a2auc', 'mia_cn_a3', 'mia_cn_a1tpr']


def official(path):
    o = pd.read_csv(path)
    o = o[o.eval_seed == 42].pivot_table(index='id', columns='degree', values='wsd')
    return o.rename(columns={1: 'wsd1', 2: 'wsd2', 3: 'wsd3'})


def rf_common(path):
    r = pd.read_csv(path)
    return r.groupby('id').agg(rf_cn=('pr_auc', 'mean'), rf_cn_roc=('roc_auc', 'mean'))


def common_cols(df):
    return df.assign(spear=df.V_spearman_err, bill=df.V_bill_tvd, c2st_cat=df.V_c2st_categorical_only,
                     c2st_orig=df.V_c2st_original, c2st_num=df.V_c2st_numeric_only, xgb_cn=df.V_xgb_common_pr,
                     xgb_cn_roc=df.V_xgb_common_roc, xgb_full=df.V_xgb_full_pr, xgb_full_roc=df.V_xgb_full_roc,
                     rf_full=df.V_rf_pr, rf_full_roc=df.V_rf_roc, mia_full_a1tpr=df.V_A1_tpr_rand,
                     mia_full_max=df.V_max_auc, mia_full_a2=df.V_A2_tpr_rand,
                     mia_full_a1=df.V_A1_auc, mia_full_a2auc=df.V_A2_auc, mia_full_a3=df.V_A3_auc)


def mia_cn(m):
    """Common-N MIA columns from a stored mia_common_n record (means over the 5 draws)."""
    return dict(mia_cn_max=m['max_auc'], mia_cn_a2=m['A2_tpr1_rand'], mia_cn_a1=m['A1_auc'], mia_cn_a2auc=m['A2_auc'],
                mia_cn_a3=m['A3_auc'], mia_cn_a1tpr=m['A1_tpr1_rand'])


def load104():
    man = X.manifest()['outputs']
    rows, missing = [], []
    for it in man:
        p = X.RUNS / it['id'] / 'result.json'
        if not p.exists():
            missing.append(it['id'])
            continue
        r = C.read(p)
        row = A.flat(r)
        m = r['mia_common_n']
        row.update(model=it['model'], **mia_cn(m))
        rows.append(row)
    df = common_cols(pd.DataFrame(rows)).set_index('id')
    df = df.join(official(OUT / 'official_wsd/official.csv')).join(rf_common(OUT / 'rf_common_n/per_output.csv'))
    return df.reset_index(), missing


def load103():
    names = dict(OLD, **IMPROVED)
    df = pd.read_csv(R103 / 'summary/per_output.csv')
    df = df[(df.group == 'main') & df.label.isin(names)].copy()
    df['label'] = df.label.map(names)
    df = common_cols(df)
    # outputs already at the common N: the common-N reference is the full output; larger outputs: EXP-104 addendum 2
    df = df.assign(mia_cn_max=df.V_max_auc, mia_cn_a2=df.V_A2_tpr_rand, mia_cn_a1=df.V_A1_auc,
                   mia_cn_a2auc=df.V_A2_auc, mia_cn_a3=df.V_A3_auc, mia_cn_a1tpr=df.V_A1_tpr_rand).set_index('id')
    big = df.rows > df.dataset.map(X.COMMON_N)
    df.loc[big, MIA_CN] = np.nan
    extra = [C.read(p) for p in sorted((OUT / 'mia_common_extra').glob('*.json'))]
    if extra:
        df.update(pd.DataFrame([dict(id=r['id'], **mia_cn(r['mia_common_n'])) for r in extra]).set_index('id'))
    df = df.join(official(R103 / 'official_wsd/official.csv')).join(rf_common(R103 / 'rf_common_n/per_output.csv'))
    return df.reset_index()


def by_setting(df):
    keys = list(dict.fromkeys(k for k, *_ in CORE + FULL_N + EXTRA + FULL_TABLE))
    out = []
    for (lab, d), sub in df.groupby(['label', 'dataset']):
        for k in keys:
            v = sub[k].astype(float)
            if v.notna().sum() < 3:   # only complete seed 0/1/2 sets; never a partial-seed mean
                continue
            out.append(dict(label=lab, dataset=d, metric=k, n_seeds=int(v.notna().sum()), mean=v.mean(),
                            gen_seed_sd=v.std(ddof=1), values=json.dumps([round(x, 6) for x in v])))
    return pd.DataFrame(out)


def checks(df104):
    """Environment / pipeline equivalence: recomputed real baselines and official WSD baseline vs EXP-103; recomputed
    legacy values vs the baseline_pipeline_v1 legacy_v2 evaluation of the same files."""
    out = {}
    for d in ('adult', 'default_credit'):
        a = C.read(X.RUNS / f'real_baseline/{d}/result.json')
        b = C.read(R103 / f'runs/real_baseline/{d}/result.json')
        out[f'real_{d}'] = dict(xgb_common=[a['xgb_common_n']['pr_auc'], b['xgb_common_n']['pr_auc']],
                                rf_v3=[a['rf_v3']['pr_auc'], b['rf_v3']['pr_auc']],
                                trtr=[a['xgb_full_trtr']['pr_auc'], b['xgb_full_trtr']['pr_auc']])
        out[f'real_{d}']['match'] = all(abs(x - y) < 1e-12 for x, y in out[f'real_{d}'].values())
    o4 = pd.read_csv(OUT / 'official_wsd/official.csv')
    o3 = pd.read_csv(R103 / 'official_wsd/official.csv')
    k = ['id', 'eval_seed', 'degree']
    m = o4[o4.group == 'baseline'].merge(o3[o3.group == 'baseline'], on=k)
    out['official_wsd_baseline_match'] = dict(n=len(m), max_abs_diff=float((m.wsd_x - m.wsd_y).abs().max()))
    r4 = pd.read_csv(OUT / 'rf_common_n/per_output.csv')
    r3 = pd.read_csv(R103 / 'rf_common_n/per_output.csv')
    m = r4[r4.group == 'real'].merge(r3[r3.group == 'real'], on=['id', 'draw'])
    out['rf_common_real_match'] = dict(n=len(m), max_abs_diff=float((m.pr_auc_x - m.pr_auc_y).abs().max()))
    lv = pd.read_csv(E.ROOT / 'results/baseline_pipeline_v1/evaluation_legacy_v2/per_seed_metrics.csv')
    man = {i['id']: i for i in X.manifest()['outputs']}
    j = df104.assign(sha=df104.id.map(lambda i: man[i]['sha256'])).merge(lv, left_on='sha', right_on='synthetic_sha256')
    out['legacy_vs_baseline_pipeline_v1'] = {
        k: dict(n=len(j), max_abs_diff=float((j[a] - j[b]).abs().max()))
        for k, a, b in (('xgb_pr', 'L_xgb_pr', 'tstr_pr_auc'), ('rf_pr_leaf1', 'L_rf_pr', 'rf_pr_auc'),
                        ('c2st', 'L_c2st', 'c2st_auc'), ('mia_auc', 'L_mia_auc', 'mia_auc'),
                        ('wd1', 'L_wd1', 'wd1'), ('wd5', 'L_wd5', 'wd5'))}
    out['xgb_full_matches_legacy'] = int(df104.xgb_full_matches_legacy.sum())
    return out


def cell(v, pct):
    if v is None or not np.isfinite(v['mean']):
        return '—'
    if not np.isfinite(v['sd']):   # a single output (eval_v3): value only, no generation-seed SD
        return f"{v['mean'] * 100:.2f}%" if pct else f"{v['mean']:.4f}"
    if pct:
        return f"{v['mean'] * 100:.2f}% ± {v['sd'] * 100:.2f}pp"
    return f"{v['mean']:.4f} ± {v['sd']:.4f}"


def table(bs, dataset, labels, rows, colour, blue_ref=None):
    """Seed mean ± SD per column. colour: red = best among `labels`; blue_ref: columns not in blue_ref that beat the
    best of the blue_ref columns are blue (EXP-103 v3.1 rule)."""
    sub = bs[bs.dataset == dataset]
    get = lambda lab, k: (lambda r: None if r.empty else dict(mean=r['mean'].iloc[0], sd=r['gen_seed_sd'].iloc[0]))(
        sub[(sub.label == lab) & (sub.metric == k)])
    lines = ['| 지표 | ' + ' | '.join(labels) + ' |', '| --- |' + ' ---: |' * len(labels)]
    for k, name, direction, pct in rows:
        vals = {lab: get(lab, k) for lab in labels}
        if all(v is None for v in vals.values()):
            continue
        key = {'high': lambda m: -m, 'low': lambda m: m, 'half': lambda m: abs(m - .5)}[direction]
        scores = {lab: key(v['mean']) for lab, v in vals.items() if v is not None}
        best = min(scores.values()) if colour and scores else None
        ref = [scores[lab] for lab in (blue_ref or []) if lab in scores]
        cells = []
        for lab in labels:
            c = cell(vals[lab], pct)
            if best is not None and lab in scores and scores[lab] == best:
                c = f'<span style="color: #ff3333;">{c}</span>'
            elif ref and lab in scores and lab not in blue_ref and scores[lab] < min(ref):
                c = f'<span style="color: #4da3ff;">{c}</span>'
            cells.append(c)
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def real_line(d):
    a = C.read(X.RUNS / f'real_baseline/{d}/result.json')
    xs = [r['pr_auc'] for r in a['xgb_common_n']['draws']]
    rf = pd.read_csv(OUT / 'rf_common_n/per_output.csv')
    rs = rf[rf.id == f'real_baseline/{d}'].pr_auc
    o = pd.concat([pd.read_csv(R103 / f'official_wsd/{f}.csv') for f in ('official', 'var_a', 'var_b', 'var_c')])
    o = o[(o.group == 'baseline') & (o.dataset == d)].groupby('degree').wsd.agg(['mean', 'std'])
    sp = a['relations_train_vs_holdout']['spearman_error']
    wd = ' / '.join(f"{o.loc[g, 'mean']:.4f} ± {o.loc[g, 'std']:.4f}" for g in (1, 2, 3))
    return (f'실제 기준선(같은 N, Train 5회 추출): XGB PR-AUC **{np.mean(xs):.4f} ± {np.std(xs, ddof=1):.4f}**, '
            f'RF PR-AUC **{rs.mean():.4f} ± {rs.std(ddof=1):.4f}**. 실제 Train 전체: XGB PR-AUC '
            f"{a['xgb_full_trtr']['pr_auc']:.4f}. Tab-PE 공식 WD 같은 모집단 기준선(Train↔Holdout, n=1,000, 평가 seed 10개, "
            f'EXP-103): 1/2/3-way **{wd}**. Spearman 오차 Train↔Holdout {sp:.4f}.')


def render(bs, df104, chk, missing):
    names = {'adult': 'Adult', 'default_credit': 'Default Credit'}
    sizes = {'adult': '40,000 / 2,000', 'default_credit': '24,000 / 2,400'}
    done = len(df104)
    parts = [f"""# 네 baseline (paper_aligned) · v3 평가

갱신: {X.now()[:19]} UTC · 평가 **{done}/24** · 미완료 {len(missing)}

`결과표(new)/4개_baseline_Adult_Default_비교.md`(legacy·v2 지표)와 같은 paper_aligned 출력 24개를, EXP-103에서 동결한 **v3.4 지표**로 다시 평가한 표다(EXP-104). 두 표는 지표 정의가 달라 같은 행끼리 섞어 읽지 않는다. 기록: `experiments/EXP-104_v3_paper_aligned_baselines.md`.

## 1. 비교 설정

| 열 | 출력 | 생성량 (전체 / 공통 N) | DP |
|---|---|---|---|
| Tab-PE (EXP-102) · AIM (EXP-102) · PrivPGD (EXP-037) · TabDiff (EXP-067) | 기존 v3 기준선(EXP-103 값 그대로) | Adult 2,000 · Default 2,400 (이미 공통 N) | ε=1, δ=1e-6 (TabDiff 비-DP) |
| AIM (paper_aligned) · PrivPGD (paper_aligned) | baseline_pipeline_v1 paper_aligned (구간 중앙값 실수 복원) | Adult {sizes['adult']} · Default {sizes['default_credit']} | ε=1, δ=1e-6, 비밀 난수 확인(EXP-104 5.1) |
| TabDiff (EXP-067 큰 N 출력) | paper_aligned TabDiff. EXP-067과 같은 모델·샘플링 흐름이라 앞 2,000/2,400행이 EXP-067 출력과 같다 | 위와 같음 | 비-DP |
| Tab-PE (paper_aligned) — **별도 블록, 주 비교 제외** | 출력 행의 약 50–56%에 `__UNKNOWN__` 범주(Train 0개). 원인 확정 전까지 제외(EXP-104 5.2) | 위와 같음 | ε=1, δ=1e-6, 비밀 난수 확인 |

| 조건 | 내용 |
|---|---|
| 데이터 | EXP-022 Train · Holdout · Test (sha = EXP-103 동결 입력) |
| 반복 | 생성 seed 0·1·2, 값은 평균 ± 표본 SD(ddof=1, 생성 seed 변동) |
| 공통 N | 큰 출력은 Adult 2,000 / Default 2,400행을 고정 5회 비복원 추출(`seeds.common_n`). XGB·RF·MIA(공통 N)는 5회 평균 |
| MIA | A1–A3(v3). **공개본** = 공개한 출력 전체를 참조, **공통 N** = 참조를 같은 5회 추출로 축소(EXP-104 추가 항목, 결과 전 기록) |
| WD | 주 WD = Tab-PE 공식 `ComputeWSD`(v3.3, seed 42, n=1,000). 순위 변환 WD는 부록 |
| 코드 | EXP-103 코드 무수정, 경로만 래퍼에서 교체(`scripts/exp104_v3_paper_aligned.py`) |

**숫자 색상:** 빨간색은 주 비교 열(별도 블록 제외) 중 반올림 전 평균이 가장 좋은 값이고, 동률이면 모두 표시한다. ↑는 큰 값, ↓는 작은 값, →0.5는 |평균−0.5|가 작은 값이 좋다. 색은 수치상 비교일 뿐 유의성이나 더 강한 DP 보장을 뜻하지 않는다. 기존 기준선은 출력이 이미 공통 N이라 공개본·공통 N MIA, 공통·전체 N 값이 같다.
"""]
    for d in ('adult', 'default_credit'):
        parts.append(f"""## 2. 핵심 비교표 — {names[d]}

{real_line(d)}

{table(bs, d, MAIN, CORE, True)}

**전체 N (별도 행).** 공통 N으로 줄이지 않고 출력 전체로 학습한 값이다. 생성량 효과가 섞인다.

{table(bs, d, MAIN, FULL_N, True)}

**별도 블록 · Tab-PE (paper_aligned), 주 비교 제외.** 같은 행 순서이고, 참고로 Tab-PE (EXP-102)를 옆에 둔다. 색은 표시하지 않는다.

{table(bs, d, ['Tab-PE (EXP-102)'] + EXCLUDED, CORE + FULL_N, False)}
""")
    parts.append('## 3. 부록 — 나머지 v3 지표\n')
    for d in ('adult', 'default_credit'):
        parts.append(f'### {names[d]}\n\n' + table(bs, d, MAIN + EXCLUDED, EXTRA, False) + '\n')
    real = all(chk[f'real_{d}']['match'] for d in ('adult', 'default_credit'))
    lv = chk['legacy_vs_baseline_pipeline_v1']
    parts.append(f"""## 4. 점검

| 항목 | 결과 |
|---|---|
| 실제 기준선 재계산 = EXP-103 값 (XGB 공통 N · RF v3 · TRTR) | {'일치' if real else '불일치'} |
| 공식 WSD Train↔Holdout 기준선 재계산 vs EXP-103 | {chk['official_wsd_baseline_match']['n']}칸, 최대 차이 {chk['official_wsd_baseline_match']['max_abs_diff']:.1e} |
| RF 공통 N 실제 기준선 재계산 vs EXP-103 | {chk['rf_common_real_match']['n']}칸, 최대 차이 {chk['rf_common_real_match']['max_abs_diff']:.1e} |
| v3 실행 안 legacy 재계산 vs `결과표(new)` legacy·v2 평가 (같은 파일 sha로 연결) | {', '.join(f"{k} 최대 차이 {v['max_abs_diff']:.1e}" for k, v in lv.items())} ({lv['xgb_pr']['n']}개) |
| XGB 전체 N 재적합 = legacy v2_dense 값 | {chk['xgb_full_matches_legacy']}/{done} |

출처: `results/exp104_v3_paper_aligned/summary/{{per_output,by_setting}}.csv`, `checks.json`; 기존 기준선 값은 `진원규/EXP-103_v3_reevaluation/results/{{summary/per_output.csv, official_wsd/official.csv, rf_common_n/per_output.csv}}`.
""")
    return '\n'.join(parts)


def render2(bs, df104, missing):
    names = {'adult': 'Adult', 'default_credit': 'Default Credit'}
    parts = [f"""# 기준선 + 개선 방법 · v3 통합 비교

갱신: {X.now()[:19]} UTC · paper_aligned 평가 **{len(df104)}/24**

새 baseline(paper_aligned, EXP-104)과 기존 v3 기준선·개선 방법(`결과표/DP_7개방법_대표설정_비교.md`의 대표 설정, EXP-103 값)을 **같은 v3.4 지표**로 한 표에 놓았다. 개선 방법 값은 EXP-103 동결 평가 결과를 그대로 옮겼고 다시 계산하지 않았다. 예외는 큰 출력(C0 최대 생성량·DPA·CAL·T 중간 생성량)의 **공통 N MIA**로, 같은 규칙으로 EXP-104 추가 항목 2에서 계산했다. 기준선만의 표는 `결과표(new)/4개_baseline_v3_평가.md`, 기록은 `experiments/EXP-104_v3_paper_aligned_baselines.md`.

| 열 묶음 | 열 | 출처 |
|---|---|---|
| DP 기준선 | Tab-PE (EXP-102) · AIM (EXP-102) · PrivPGD (EXP-037) · AIM (paper_aligned) · PrivPGD (paper_aligned) | EXP-103 / EXP-104 |
| 개선 방법 (DP, ε=1) | {' · '.join(IMPROVED.values())} | EXP-103 (설정 설명은 `결과표/DP_7개방법_대표설정_비교.md` 1절) |
| 비-DP 참고 | TabDiff (EXP-067) · TabDiff (EXP-067 큰 N 출력) | EXP-103 / EXP-104 |

- Tab-PE (paper_aligned)는 `__UNKNOWN__` 원인 확정 전까지 넣지 않는다(EXP-104 5.2, 값은 기준선 표의 별도 블록).
- 생성량: 기존 기준선·C0·T·A는 Adult 2,000 / Default 2,400행, C0 최대 생성량·DPA·CAL은 39,000 / 24,000행, T 중간 생성량은 19,500 / 12,000행, paper_aligned는 40,000 / 24,000행이다. 주 비교는 공통 N(2,000/2,400행 고정 5회 추출)이다.
- Default DPA는 EXP-096 재실행 대기로 비어 있다(`—`).

**숫자 색상:** 빨간색은 표 전체 열(TabDiff 포함) 중 반올림 전 평균이 가장 좋은 값이고, 동률이면 모두 표시한다. 파란색은 DP 기준선 5개 열 중 가장 좋은 값보다 좋은 값이다. 대표 비교표의 파란색은 기준선이 Tab-PE·AIM·PrivPGD 3개였으므로 paper_aligned 기준선이 더 좋은 행에서는 파란 칸이 줄 수 있다. ↑는 큰 값, ↓는 작은 값, →0.5는 |평균−0.5|가 작은 값이 좋다. 색은 수치상 비교일 뿐 유의성이나 더 강한 DP 보장을 뜻하지 않는다. MIA와 Adult WD 상위권의 차이는 평가 불확실성보다 작다(EXP-103 보고서 4절).
"""]
    for d in ('adult', 'default_credit'):
        parts.append(f"""## {names[d]} — 핵심 지표

seed 0·1·2 평균 ± 표본 SD(생성 seed 변동). {real_line(d)}

{table(bs, d, ALL, CORE, True, DP_BASE)}

**전체 N (별도 행)** — 생성량 효과가 섞인다.

{table(bs, d, ALL, FULL_N, True, DP_BASE)}
""")
    parts.append("""## 전체 지표표 (v3, 보조 지표 포함)

핵심 표에서 뺀 지표(공격별 MIA, ROC-AUC, 전체 N utility, 공식 2-way WD, 순위 변환 WD, C2ST 원본·수치만)를 포함한 전체판이다. 행 구성은 EXP-103 전체 지표표(`결과표/DP_7개방법_대표설정_비교.md` "전체 지표표 (v3, 참고)")와 같고, 공통 N MIA 행을 더했다. 색 규칙은 위 핵심 표와 같다. 출력이 이미 공통 N인 열은 공개본·공통 N MIA, 공통·전체 N utility 값이 같다.
""")
    for d in ('adult', 'default_credit'):
        parts.append(f"**{names[d]}**\n\n{table(bs, d, ALL, FULL_TABLE, True, DP_BASE)}\n")
    parts.append("""## Privacy 열의 보장 범위 (EXP-100 · EXP-102 · EXP-104)

| 설정 | (i) 고정 기전 보장 | (ii) 현재 산출물·절차 |
|---|---|---|
| AIM·Tab-PE (EXP-102 재생성) | ✅ | 난수 항목 해소(비밀 난수 호출 수 일치 12/12는 보조 검증). 공동 공개 ⚠️ |
| AIM·PrivPGD (paper_aligned) | EXP-104는 기전·예산을 독립 재계산하지 않았다(실행 기록의 ε=1·δ=1e-6, 회계값만 확인) | 난수 항목 확인: 비밀 Generator 호출 수 = 설계상 DP 추출 수(AIM 6/6), PrivPGD 보호 난수·seed 미저장(6/6). 설정 선택·공동 공개는 확인 범위 밖 |
| PrivPGD (EXP-037) | ✅ | ⚠️ 공동 공개 |
| C0·T·C0max·Tmid·CAL·A | ✅ | ❌ 같은 Train 결과를 본 설정 선택 |
| DPA | ✅(코드상 배분), 실행 비용 독립 재계산 ❓ | ❌ 설정 선택 |
| TabDiff | 비-DP | — |
| 전체 | 유한정밀도 난수 구현 ❓ | |

출처: `results/exp104_v3_paper_aligned/summary/by_setting.csv`(EXP-103 값 포함), `results/exp104_v3_paper_aligned/mia_common_extra/per_output.csv`, `진원규/EXP-103_v3_reevaluation/results/`.
""")
    return '\n'.join(parts)


def main():
    S.mkdir(parents=True, exist_ok=True)
    df104, missing = load104()
    df = pd.concat([load103(), df104], ignore_index=True)
    df.to_csv(S / 'per_output.csv', index=False)
    bs = by_setting(df)
    bs.to_csv(S / 'by_setting.csv', index=False)
    chk = checks(df104)
    C.save(S / 'checks.json', chk)
    DOC.write_text(render(bs, df104, chk, missing), encoding='utf-8')
    DOC2.write_text(render2(bs, df104, missing), encoding='utf-8')
    print(json.dumps(chk, ensure_ascii=False, indent=1))
    print('missing', missing)


if __name__ == '__main__':
    main()
