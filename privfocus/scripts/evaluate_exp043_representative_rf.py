"""Fixed Random Forest utility extension for the nine representative settings.

Reads existing final synthetic data and the frozen EXP022 splits. Writes separate
evaluation outputs, then adds RF rows to the user's two comparison documents.
"""
import argparse
import csv
import gc
import json
import math
import os
import re
import shutil
import statistics
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from exp022_common import DATA, ROOT, now, read_json, save_json, sha

OUT = ROOT / 'results/exp043_representative_random_forest'
DOC = ROOT / 'experiments/EXP-043_representative_random_forest.md'
PROGRESS = ROOT / '김영석/진행현황/대표설정_RandomForest_평가_진행현황.md'
SOURCE = ROOT / 'results/exp038_m10_numeric_joint/summary/comparison_revisions/2026-10-07T04-15-28Z_N1_replacement/selected_runs.csv'
TABLES = [ROOT / '김영석/분석자료/DP_7개방법_대표설정_비교.md',
          ROOT / 'results/exp036_hybrid_marginal_mutation/summary/comparison_revisions/2026-10-07T04-11-22Z/DP_7개방법_대표설정_비교.md']
LABELS = ['Tab-PE', 'AIM', 'PrivPGD', '아이디어1 · E', '아이디어2 · H10',
          '아이디어2 · N1', '아이디어3 · B', '아이디어4 · H10', '아이디어5 · λ0.1']
DATASETS = {'adult': 'Adult', 'default_credit': 'Default Credit'}
SIZES = {'adult': (39116, 4844, 2000), 'default_credit': (23995, 3003, 2400)}
PARAMS = RandomForestClassifier(random_state=42, n_jobs=4).get_params()


def text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(value, encoding='utf-8')
    os.replace(tmp, path)


def check_manifest():
    frozen = read_json(OUT / 'source_manifest.json')['sha256']
    changed = [p for p, h in frozen.items() if not Path(p).exists() or sha(p) != h]
    if changed:
        raise RuntimeError('Frozen evaluation inputs changed: ' + ', '.join(changed))


def jobs():
    rows = list(csv.DictReader((OUT / 'selected_runs.csv').open()))
    result = []
    for dataset in DATASETS:
        result.append(dict(dataset=dataset, representative='Real Train', method='TRTR',
                           seed=None, kind='TRTR', path=str(DATA / dataset / 'train.csv'),
                           result_key=f'TRTR/{dataset}'))
        for index, label in enumerate(LABELS):
            selected = sorted((r for r in rows if r['dataset'] == dataset and r['representative'] == label),
                              key=lambda r: int(r['seed']))
            assert len(selected) == 3 and {int(r['seed']) for r in selected} == {0, 1, 2}
            for r in selected:
                result.append(dict(dataset=dataset, representative=label, method=r['method'],
                                   seed=int(r['seed']), kind='TSTR', experiment=r['experiment'],
                                   path=str(Path(r['output']) / 'synthetic.csv'),
                                   result_key=f'TSTR/{dataset}/method{index:02d}/seed{r["seed"]}'))
    return result


def progress(state, all_jobs):
    lines = ['# 대표설정 Random Forest 평가', '',
             f'갱신: {now()} · 합성 데이터 RF 평가 {state["completed_tstr"]}/54 · 실제 Train 기준 평가 {state["completed_trtr"]}/2', '',
             '| 데이터셋 | 방법·설정 | 생성 seed | 작업현황 |', '|---|---|---:|---|']
    for j in all_jobs:
        record = state['jobs'].get(j['result_key'], {})
        status = record.get('status', 'pending')
        icon = {'passed': '✅ 완료', 'running': '🟡 진행중', 'failed': '❌ 실패', 'pending': '⬜ 시작안함'}[status]
        lines.append(f'| {DATASETS[j["dataset"]]} | {j["representative"]} | {j["seed"] if j["seed"] is not None else "기준군"} | {icon} |')
    text(PROGRESS, '\n'.join(lines) + '\n')
    save_json(OUT / 'status.json', state)


def prepare():
    if OUT.exists() or DOC.exists():
        raise FileExistsError('EXP043 already exists; use --run to resume its fixed protocol.')
    if not all(t.exists() for t in TABLES):
        raise FileNotFoundError('One of the comparison documents is missing.')
    rows = list(csv.DictReader(SOURCE.open()))
    assert len(rows) == 54 and {r['representative'] for r in rows} == set(LABELS)
    frozen = {str(SOURCE): sha(SOURCE), str(Path(__file__).resolve()): sha(__file__)}
    for dataset in DATASETS:
        for name in ['schema.json', 'train.csv', 'test.csv']:
            p = DATA / dataset / name
            frozen[str(p)] = sha(p)
    for r in rows:
        p = Path(r['output']) / 'synthetic.csv'
        assert sha(p) == r['synthetic_sha256']
        evp = p.parent / 'exp027_evaluation_summary.json'
        ev = read_json(evp)
        assert ev['synthetic_sha256'] == r['synthetic_sha256']
        assert ev['synthetic_n'] == SIZES[r['dataset']][2]
        for k in ['tstr_pr_auc', 'tstr_roc_auc', 'mia_auc', 'mia_tpr1', 'wd1', 'wd2', 'wd5', 'c2st_auc']:
            assert math.isclose(float(r[k]), float(ev[k]), abs_tol=1e-12, rel_tol=1e-12)
        frozen[str(p)] = sha(p)
        frozen[str(evp)] = sha(evp)
    OUT.mkdir(parents=True)
    shutil.copy2(SOURCE, OUT / 'selected_runs.csv')
    frozen[str(OUT / 'selected_runs.csv')] = sha(OUT / 'selected_runs.csv')
    backup = OUT / 'summary/report_revisions/before_rf'
    backup.mkdir(parents=True)
    for i, table in enumerate(TABLES):
        shutil.copy2(table, backup / f'comparison_{i}_before.md')
    cfg = dict(experiment='EXP-043', prepared_at_utc=now(), methods=LABELS,
               datasets=list(DATASETS), generator_seeds=[0, 1, 2], evaluator_seed=42,
               classifier='sklearn.ensemble.RandomForestClassifier', classifier_params=PARAMS,
               setting_source='EXP023/EXP022 supplement RF defaults, random_state=42, n_jobs=4; no tuning',
               preprocessing='Same as EXP026/027 XGBoost: cats first, fixed public categories one-hot, numeric passthrough; fit only on each learning set',
               versions=dict(sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__),
               cpu_only=True, sequential=True, extra_generator_measurements=0,
               evaluation_metrics_release_dp=False, metrics=['PR-AUC (average precision)', 'ROC-AUC'],
               test_usage='Evaluation only; no hyperparameter, threshold, checkpoint or representative selection',
               generated_data='Existing final outputs only; no regeneration or changes to source evaluations',
               comparison_documents=[str(p) for p in TABLES])
    save_json(OUT / 'protocol.json', cfg)
    frozen[str(OUT / 'protocol.json')] = sha(OUT / 'protocol.json')
    save_json(OUT / 'source_manifest.json', dict(prepared_at_utc=now(), sha256=frozen))
    doc = '''# EXP-043 · 대표설정 Random Forest utility 추가 평가

| 항목 | 내용 |
|---|---|
| **기간** | 2026-10-07 ~ |
| **상태** | 🟡 진행 중 |
| **데이터셋** | Adult / Default Credit · EXP022 기존 split |
| **생성 모델** | 현재 대표설정 비교표의 9개 설정 · 기존 합성 결과 재사용 |
| **평가 모델** | Random Forest · TRTR 2개 + TSTR 54개 |
| **평가 축** | Utility 추가 · 기존 Fidelity / Privacy / XGBoost 값 유지 |

## 1. 왜 했나

사용자가 아이디어3의 utility 우위가 XGBoost 외 평가기에서도 유지되는지 확인하고, 대표설정 표에 Random Forest 결과를 추가하도록 요청했다.

## 2. 고정 설정

| 항목 | 값 |
|---|---|
| 방법 | Tab-PE / AIM / PrivPGD / 아이디어1 E / 아이디어2 H10 / 아이디어2 N1 / 아이디어3 B / 아이디어4 H10 / 아이디어5 λ0.1 |
| Adult | Train 39,116 / Test 4,844 / 각 Synthetic 2,000 · target income (>50K) |
| Default Credit | Train 23,995 / Test 3,003 / 각 Synthetic 2,400 · target default payment next month (1) |
| 생성 seed / 평가 seed | 0,1,2 / 42 (모든 RF 학습에 동일한 평가 seed) |
| Random Forest | EXP023 RF 설정: 100 trees, criterion=gini, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=sqrt, bootstrap=True, class_weight=None, random_state=42, n_jobs=4 |
| 전처리 | 기존 XGBoost와 동일: 공개 범주 목록 one-hot → 수치 passthrough, 각 학습 집합에서만 fit; Test는 transform/predict만 |
| 평가 | TRTR: Real Train→Real Test / TSTR: 각 Synthetic→동일 Real Test · PR-AUC=average precision, ROC-AUC |
| 실행 | CPU 순차 실행, RF thread 최대 4개, GPU 사용 없음 |
| DP | 생성 재실행·추가 private measurement 없음. 원본 Test 기반 평가 수치는 별도 non-DP 연구 진단 |
| 입력 보존 | 54개 합성 CSV, 기존 평가 JSON, Train/Test/schema hash를 실행 전후 확인 |

## 3. 타임라인

| 날짜 (UTC) | 단계 | 결과 | 상태 |
|---|---|---|---|
| 2026-10-07 | 54개 최종 출력 및 기존 지표 검증, 평가 설정·입력 hash 고정 | protocol.json / source_manifest.json | ✅ |
| 2026-10-07 | TRTR 2개 / TSTR 54개 Random Forest 학습·평가 | runs/ · status.json | 🟡 |

## 4. 결과

진행 중. 결과는 저장된 runs/*/summary.json에서 집계하며 대표설정 비교표에 RF PR-AUC / ROC-AUC 행을 추가한다.

## 5. 해석·한계

RF 설정을 Test 성능에 맞춰 조정하지 않는다. 생성 seed는 3개이며 RF seed는 42로 고정하므로 표준편차는 생성 결과 간 차이를 나타낸다. 다른 예측기·데이터셋까지의 일반화나 formal DP 우위를 보장하지 않는다.

## 6. 재현 정보

- 실행 코드: scripts/evaluate_exp043_representative_rf.py (--prepare → --run)
- 실행 환경: .runtime/envs/privpgd/bin/python · 패키지 버전과 모든 RF parameter는 protocol.json
- 결과: results/exp043_representative_random_forest/
- 입력·기존 결과 출처: selected_runs.csv / source_manifest.json
- 진행현황: 김영석/진행현황/대표설정_RandomForest_평가_진행현황.md
'''
    text(DOC, doc)
    register = '| [EXP-043](EXP-043_representative_random_forest.md) | 2026-10-07 | 🟡 진행 중 | Adult · Default Credit | EXP022 동일 split · Synthetic 2,000/2,400 | 기존 대표설정 9개 재사용 | Random Forest TSTR 54개 + TRTR 2개 · 기존 XGBoost 비교에 추가 |'
    readme = ROOT / 'experiments/README.md'
    old = readme.read_text()
    assert '| [EXP-043]' not in old
    text(readme, old.replace('상태 표기: ✅ 완료', register + '\n\n상태 표기: ✅ 완료', 1))
    state = dict(status='prepared', prepared_at_utc=now(), completed_tstr=0, completed_trtr=0, failed=0, jobs={})
    progress(state, jobs())
    print(json.dumps(dict(status='prepared', synthetic_outputs=54, frozen_files=len(frozen), output=str(OUT)), ensure_ascii=False), flush=True)


def load_frame(path, dataset, kind):
    schema = read_json(DATA / dataset / 'schema.json')
    fields = schema['fields']
    df = pd.read_csv(path, dtype={c: str for c, f in fields.items() if f['type'] == 'cat'}, keep_default_na=False)
    expected = SIZES[dataset][0 if kind == 'TRTR' else 1 if kind == 'TEST' else 2]
    assert len(df) == expected and list(df.columns) == schema['columns']
    assert not df.isna().any().any()
    for c, field in fields.items():
        if field['type'] == 'cat':
            assert set(df[c]).issubset(set(field['categories'])), (path, c)
        else:
            assert np.isfinite(df[c].to_numpy(dtype=float)).all(), (path, c)
    return df, schema


def evaluate(job):
    started = time.monotonic()
    dataset = job['dataset']
    path = Path(job['path'])
    out = OUT / 'runs' / job['result_key']
    if (out / 'summary.json').exists():
        return read_json(out / 'summary.json')
    train, schema = load_frame(path, dataset, job['kind'])
    test, _ = load_frame(DATA / dataset / 'test.csv', dataset, 'TEST')
    target, fields = schema['target'], schema['fields']
    positive = fields[target]['categories'][1]
    features = [c for c in schema['columns'] if c != target]
    cats = [c for c, f in fields.items() if f['type'] == 'cat' and c != target]
    nums = [c for c, f in fields.items() if f['type'] != 'cat']
    pre = ColumnTransformer([
        ('cats', OneHotEncoder(categories=[fields[c]['categories'] for c in cats], handle_unknown='ignore'), cats),
        ('nums', 'passthrough', nums)])
    model = Pipeline([('input', pre), ('model', RandomForestClassifier(**read_json(OUT / 'protocol.json')['classifier_params']))])
    y_train = (train[target] == positive).astype(int)
    y_test = (test[target] == positive).astype(int).to_numpy()
    assert y_train.nunique() == 2 and len(np.unique(y_test)) == 2
    fitted = time.monotonic()
    model.fit(train[features], y_train)
    fit_seconds = time.monotonic() - fitted
    assert list(model.named_steps['model'].classes_) == [0, 1]
    prob = model.predict_proba(test[features])[:, 1]
    assert len(prob) == len(test) and np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'test_predictions.npz', truth=y_test, probability=prob)
    result = dict(**job, status='passed', pr_auc=float(average_precision_score(y_test, prob)),
                  roc_auc=float(roc_auc_score(y_test, prob)), train_rows=len(train), test_rows=len(test),
                  positive_class=positive, train_class_counts=train[target].value_counts().to_dict(),
                  test_class_counts=test[target].value_counts().to_dict(), train_sha256=sha(path),
                  test_sha256=sha(DATA / dataset / 'test.csv'), schema_sha256=sha(DATA / dataset / 'schema.json'),
                  protocol_sha256=sha(OUT / 'protocol.json'), prediction_sha256=sha(out / 'test_predictions.npz'),
                  fit_seconds=fit_seconds, elapsed_seconds=time.monotonic() - started, finished_at_utc=now())
    save_json(out / 'summary.json', result)
    print(f'{dataset}/{job["representative"]}/seed{job["seed"]}: PR={result["pr_auc"]:.6f} ROC={result["roc_auc"]:.6f} ({result["elapsed_seconds"]:.2f}s)', flush=True)
    del model, train, test
    gc.collect()
    return result


def summary():
    check_manifest()
    all_jobs = jobs()
    records = []
    for j in all_jobs:
        p = OUT / 'runs' / j['result_key']
        r = read_json(p / 'summary.json')
        assert r['status'] == 'passed' and r['protocol_sha256'] == sha(OUT / 'protocol.json')
        assert r['train_sha256'] == sha(j['path'])
        assert r['test_sha256'] == sha(DATA / j['dataset'] / 'test.csv')
        assert r['prediction_sha256'] == sha(p / 'test_predictions.npz')
        with np.load(p / 'test_predictions.npz') as prediction:
            truth, prob = prediction['truth'], prediction['probability']
        test, schema = load_frame(DATA / j['dataset'] / 'test.csv', j['dataset'], 'TEST')
        assert np.array_equal(truth, (test[schema['target']] == r['positive_class']).astype(int).to_numpy())
        assert math.isclose(r['pr_auc'], average_precision_score(truth, prob), abs_tol=1e-14)
        assert math.isclose(r['roc_auc'], roc_auc_score(truth, prob), abs_tol=1e-14)
        records.append(r)
    tstr = [r for r in records if r['kind'] == 'TSTR']
    baseline = {r['dataset']: r for r in records if r['kind'] == 'TRTR'}
    assert len(tstr) == 54 and len(baseline) == 2
    pd.DataFrame(records).to_csv(OUT / 'summary/runs.csv', index=False)
    means, winners = [], {}
    for dataset in DATASETS:
        winners[dataset] = {}
        for label in LABELS:
            g = [r for r in tstr if r['dataset'] == dataset and r['representative'] == label]
            assert len(g) == 3
            means.append(dict(dataset=dataset, representative=label, n=3,
                              rf_pr_auc=statistics.mean(r['pr_auc'] for r in g),
                              rf_pr_auc_sd=statistics.stdev(r['pr_auc'] for r in g),
                              rf_roc_auc=statistics.mean(r['roc_auc'] for r in g),
                              rf_roc_auc_sd=statistics.stdev(r['roc_auc'] for r in g),
                              rf_trtr_pr_auc=baseline[dataset]['pr_auc'], rf_trtr_roc_auc=baseline[dataset]['roc_auc']))
        for k in ['rf_pr_auc', 'rf_roc_auc']:
            local = [r for r in means if r['dataset'] == dataset]
            best = max(r[k] for r in local)
            winners[dataset][k] = [r['representative'] for r in local if math.isclose(r[k], best, abs_tol=1e-14, rel_tol=0)]
    pd.DataFrame(means).to_csv(OUT / 'summary/mean_sd.csv', index=False)
    joined = []
    for prior in csv.DictReader((OUT / 'selected_runs.csv').open()):
        r = next(r for r in tstr if r['dataset'] == prior['dataset'] and r['representative'] == prior['representative'] and r['seed'] == int(prior['seed']))
        joined.append(dict(prior, rf_pr_auc=r['pr_auc'], rf_roc_auc=r['roc_auc'], rf_result_key=r['result_key']))
    pd.DataFrame(joined).to_csv(OUT / 'summary/comparison_runs.csv', index=False)
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    for index, table in enumerate(TABLES):
        old = (OUT / f'summary/report_revisions/before_rf/comparison_{index}_before.md').read_text()
        assert table.read_text() == old, 'Comparison was edited during RF evaluation; do not overwrite concurrent changes.'
        new = re.sub(r'^갱신:.*$', f'갱신: {stamp}. 기존 합성 데이터 54개(9설정 × 2데이터셋 × 3seed)에 Random Forest TSTR 54회·TRTR 2회 평가를 추가했다. 생성 재실행 없음; 기존 XGBoost·Fidelity·Privacy 값 유지.', old, count=1, flags=re.M)
        new = new.replace('| Utility 평가 | 합성 데이터로 XGBoost 학습 → 동일 실제 Test · PR-AUC / ROC-AUC |', '| Utility 평가 | 합성 데이터로 XGBoost 및 Random Forest 각각 학습 → 동일 실제 Test · PR-AUC / ROC-AUC |')
        new = new.replace('**8개 지표**', '**10개 지표 행** (Utility는 XGBoost / Random Forest 각각 표시)')
        for dataset, heading in DATASETS.items():
            pattern = r'(### ' + re.escape(heading) + r'\n\n)(각 방법[^\n]*)(\n\n)(\| 지표 \|[^\n]*\n\| ---[^\n]*\n(?:\| <span[^\n]*\n){8})'
            match = re.search(pattern, new)
            assert match, (dataset, 'Expected existing eight-row comparison table')
            lines = match.group(4).splitlines()
            assert all(len(line.strip('|').split('|')) == 10 for line in lines)
            local = [next(r for r in means if r['dataset'] == dataset and r['representative'] == label) for label in LABELS]
            rf_lines = []
            for metric, name in [('rf_pr_auc', 'RF PR-AUC ↑ (Utility)'), ('rf_roc_auc', 'RF ROC-AUC ↑ (Utility)')]:
                cells = []
                for r in local:
                    cell = f'{r[metric]:.4f} ± {r[metric + "_sd"]:.4f}'
                    if r['representative'] in winners[dataset][metric]:
                        cell = f'<span style="color: #ff3333;">{cell}</span>'
                    cells.append(cell)
                rf_lines.append('| <span style="color: #4da3ff;">' + name + '</span> | ' + ' | '.join(cells) + ' |')
            updated = []
            for line in lines:
                line = line.replace('>PR-AUC ↑ (Utility)<', '>XGB PR-AUC ↑ (Utility)<').replace('>ROC-AUC ↑ (Utility)<', '>XGB ROC-AUC ↑ (Utility)<')
                updated.append(line)
                if '>XGB ROC-AUC ↑ (Utility)<' in line:
                    updated.extend(rf_lines)
            assert len(updated) == 12
            # The old eight rows, including all highlighted numbers, stay exact.
            restored = [line.replace('>XGB PR-AUC', '>PR-AUC').replace('>XGB ROC-AUC', '>ROC-AUC')
                        for line in updated if '>RF PR-AUC' not in line and '>RF ROC-AUC' not in line]
            assert restored == lines
            original_note = match.group(2).replace('TRTR PR-AUC', 'XGB TRTR PR-AUC')
            note = original_note + f' RF TRTR PR-AUC **{baseline[dataset]["pr_auc"]:.4f}**, ROC-AUC **{baseline[dataset]["roc_auc"]:.4f}**.'
            replacement = match.group(1) + note + match.group(3) + '\n'.join(updated) + '\n'
            new = new[:match.start()] + replacement + new[match.end():]
        new = new.replace('**Adult:** 아이디어3 B가 PR-AUC·ROC-AUC와', '**Adult:** 아이디어3 B가 XGBoost PR-AUC·ROC-AUC와')
        new = new.replace('**Default Credit:** 아이디어3 B의 PR-AUC·ROC-AUC 평균이', '**Default Credit:** 아이디어3 B의 XGBoost PR-AUC·ROC-AUC 평균이')
        rf_comment = '\n\n**Random Forest 추가 평가(EXP-043):** RF는 100 trees·평가 seed42·n_jobs4로 고정하고 기존 XGBoost와 같은 공개 범주 one-hot·수치 passthrough 및 동일 실제 Test를 사용했다. 합성 생성 seed0·1·2의 평균±표본 표준편차다. RF 결과에 맞춰 설정·대표 방법을 바꾸지 않았다. 아래 기존 PR/ROC 비교 해석은 별도 표기가 없으면 XGBoost 기준이다.\n\n'
        for dataset, heading in DATASETS.items():
            pairs = []
            for metric, label in [('rf_pr_auc', 'PR-AUC'), ('rf_roc_auc', 'ROC-AUC')]:
                win = winners[dataset][metric]
                value = next(r[metric] for r in means if r['dataset'] == dataset and r['representative'] == win[0])
                pairs.append(f'{label} 최고 평균: {", ".join(win)} ({value:.4f})')
            rf_comment += f'- **{heading} RF:** ' + ' · '.join(pairs) + '.\n'
        new = new.replace('## 4. 이 표에서 읽을 수 있는 것\n', '## 4. 이 표에서 읽을 수 있는 것' + rf_comment, 1)
        new += f'\n- [Random Forest run별 결과]({OUT}/summary/runs.csv) · [평균·표준편차]({OUT}/summary/mean_sd.csv) · [평가 설정·기록]({DOC})\n'
        assert new.count('>RF PR-AUC ↑ (Utility)<') == 2 and new.count('>RF ROC-AUC ↑ (Utility)<') == 2
        text(table, new)
        text(OUT / f'summary/comparison_{index}_with_rf.md', new)
    assert TABLES[0].read_text() == TABLES[1].read_text()
    check_manifest()
    save_json(OUT / 'summary/validation.json', dict(status='passed', validated_tstr=54, validated_trtr=2,
              predictions_recomputed=56, frozen_input_hashes_verified=len(read_json(OUT / 'source_manifest.json')['sha256']),
              source_outputs_unchanged=True, original_table_metric_cells_unchanged=True,
              rf_rows_added_per_dataset=2, comparison_copies_identical=True, winners=winners, finished_at_utc=now()))
    completion = '\n\n## 7. 완료 결과\n\n'
    completion += 'TRTR 2개와 TSTR 54개 모두 통과. 입력 hash 보존, 저장된 예측 56개에서 PR/ROC 재계산 검증 완료. 기존 비교표의 8개 지표 행 숫자·빨간 강조는 그대로 유지하고 RF 2행을 추가했다.\n\n'
    completion += '| 데이터셋 | 방법 | RF PR-AUC ↑ | RF ROC-AUC ↑ |\n|---|---|---:|---:|\n'
    for r in means:
        completion += f'| {DATASETS[r["dataset"]]} | {r["representative"]} | {r["rf_pr_auc"]:.4f} ± {r["rf_pr_auc_sd"]:.4f} | {r["rf_roc_auc"]:.4f} ± {r["rf_roc_auc_sd"]:.4f} |\n'
    text(DOC, DOC.read_text().replace('| **상태** | 🟡 진행 중 |', '| **상태** | ✅ 완료 |').replace('| 🟡 |', '| ✅ |') + completion)
    readme = ROOT / 'experiments/README.md'
    content = readme.read_text().replace('| [EXP-043](EXP-043_representative_random_forest.md) | 2026-10-07 | 🟡 진행 중 |', '| [EXP-043](EXP-043_representative_random_forest.md) | 2026-10-07 | ✅ 완료 |')
    content += '\n\n<!-- EXP043_RF_FINAL -->\n### EXP-043 · 대표설정 Random Forest 추가 평가\n\n' + completion.split('| 데이터셋', 1)[0].split('## 7. 완료 결과', 1)[1] + '| 데이터셋' + completion.split('| 데이터셋', 1)[1]
    text(readme, content)
    print(json.dumps(dict(status='passed', winners=winners, baseline=baseline), ensure_ascii=False), flush=True)


def run():
    check_manifest()
    all_jobs = jobs()
    state = read_json(OUT / 'status.json')
    if state['status'] == 'passed':
        raise RuntimeError('This evaluation and report are already complete.')
    state.update(status='running', started_at_utc=state.get('started_at_utc', now()))
    try:
        for job in all_jobs:
            state['jobs'][job['result_key']] = dict(status='running')
            progress(state, all_jobs)
            result = evaluate(job)
            state['jobs'][job['result_key']] = dict(status='passed', pr_auc=result['pr_auc'], roc_auc=result['roc_auc'])
            state['completed_tstr'] = sum(v['status'] == 'passed' for k, v in state['jobs'].items() if k.startswith('TSTR/'))
            state['completed_trtr'] = sum(v['status'] == 'passed' for k, v in state['jobs'].items() if k.startswith('TRTR/'))
            progress(state, all_jobs)
        summary()
        state.update(status='passed', finished_at_utc=now())
        progress(state, all_jobs)
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), failed=1, finished_at_utc=now())
        if 'job' in locals() and state['jobs'][job['result_key']]['status'] == 'running':
            state['jobs'][job['result_key']] = dict(status='failed', error=repr(exc))
        progress(state, all_jobs)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    assert args.prepare != args.run, 'Specify exactly one of --prepare or --run.'
    prepare() if args.prepare else run()
