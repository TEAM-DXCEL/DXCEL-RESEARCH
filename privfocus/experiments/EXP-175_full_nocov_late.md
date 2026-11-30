---
metadata_schema_version: 1
experiment_id: EXP-175
title: "FULL + COVERAGE·DEFER 제거 + LATE(RAG) / LATE 없음"
performer: null
created_at: "2026-11-21T21:10:00+09:00"
design_status: frozen
objective: "최종 방법 후보(EXP-170 FULL에서 COVERAGE·DEFER를 끄고 문서 관계를 LLM+RAG 47쌍 LATE로 바꾼 것)가 FULL과 같은 품질인지, LATE를 아예 빼도 되는지 같은 ε에서 비교"
change_reason: "EXP-167·171에서 COVERAGE·DEFER의 일관된 이득이 없었고, EXP-171·173에서 RAG 관계는 수동과 비슷하며 LATE 방식이 사전정보 방식보다 같거나 나았음. 사용자 요청 2026-11-21"

lineage:
  previous_experiment_ids: [EXP-170, EXP-171, EXP-172]
  relations:
    - {experiment_id: EXP-170, condition_id: null, relation_type: reuses_dp_statistics, evidence_ref: results/exp175_full_nocov_late/protocol.json}
    - {experiment_id: EXP-170, condition_id: null, relation_type: reuses_code, evidence_ref: scripts/exp175_common.py}
    - {experiment_id: EXP-171, condition_id: B, relation_type: followup, evidence_ref: results/exp171_nocov_manual_vs_rag/B/protocol.json}
    - {experiment_id: EXP-172, condition_id: C, relation_type: followup, evidence_ref: results/exp172_privtree_resolution_no_late/protocol.json}

changes:
  - {condition_id: F_RAG, parameter: coverage_strength, before: 0.5, after: 0.0, reason: "EXP-167·171", evidence_ref: results/exp175_full_nocov_late/F_RAG/protocol.json}
  - {condition_id: F_RAG, parameter: defer_coverage_annealing, before: true, after: false, reason: "EXP-167·171", evidence_ref: results/exp175_full_nocov_late/F_RAG/protocol.json}
  - {condition_id: F_RAG, parameter: documentation_pairs, before: "수동 37쌍", after: "EXP-169 v2 RAG 47쌍", reason: "문서 관계 자동화(교수님 11-19)", evidence_ref: results/exp175_full_nocov_late/F_RAG/protocol.json}
  - {condition_id: F_NOLATE, parameter: coverage_strength, before: 0.5, after: 0.0, reason: "EXP-167·171", evidence_ref: results/exp175_full_nocov_late/F_NOLATE/protocol.json}
  - {condition_id: F_NOLATE, parameter: defer_coverage_annealing, before: true, after: false, reason: "EXP-167·171", evidence_ref: results/exp175_full_nocov_late/F_NOLATE/protocol.json}
  - {condition_id: F_NOLATE, parameter: documentation_pairs, before: "수동 37쌍", after: "없음", reason: "LATE 필요성 확인(EXP-172)", evidence_ref: results/exp175_full_nocov_late/F_NOLATE/protocol.json}
  - {condition_id: F_NOLATE, parameter: reserve_fraction_of_rho, before: 0.05, after: 0.0, reason: "LATE 없음, 예산은 AIM으로", evidence_ref: results/exp175_full_nocov_late/F_NOLATE/protocol.json}

datasets:
  - {dataset_id: 7개 데이터셋(EXP-149 입력·분할), dataset_version: null, split_id: EXP-139 bindings, split_manifest_ref: results/exp139_atom_coverage_defer/protocol.json, preprocessing_version: EXP-170}

conditions:
  - condition_id: F_RAG
    dataset_id: 7개 데이터셋
    model: "PrivTree(전체 행)+특수값 칸 + ResolutionAIM 32/16/8 + LATE(RAG47)"
    implementation_version: scripts/exp175_*.py (EXP-170 코드 무수정)
    config_ref: results/exp175_full_nocov_late/F_RAG/protocol.json
    planned_parameters: {coverage_strength: 0.0, defer_coverage_annealing: false, reserve_fraction_of_rho: 0.05, max_model_size: 80, max_iters: 1000}
    planned_repetitions: 5
    planned_seed_policy: "비밀 DP 난수 OS entropy(미저장), 공개 복원 seed 1700000+rep"
    planned_synthetic_rows: "EXP-170과 같음"
    planned_dp: {epsilon: 1, delta: 1.0e-6, adjacency: row add/remove}
  - condition_id: F_NOLATE
    dataset_id: 7개 데이터셋
    model: "PrivTree(전체 행)+특수값 칸 + ResolutionAIM 32/16/8, LATE 없음"
    implementation_version: scripts/exp175_*.py (EXP-170 코드 무수정)
    config_ref: results/exp175_full_nocov_late/F_NOLATE/protocol.json
    planned_parameters: {coverage_strength: 0.0, defer_coverage_annealing: false, reserve_fraction_of_rho: 0.0, max_model_size: 80, max_iters: 1000}
    planned_repetitions: 5
    planned_seed_policy: "비밀 DP 난수 OS entropy(미저장), 공개 복원 seed 1700000+rep"
    planned_synthetic_rows: "EXP-170과 같음"
    planned_dp: {epsilon: 1, delta: 1.0e-6, adjacency: row add/remove}

baselines:
  - {baseline_id: FULL, experiment_id: EXP-170, condition_id: PT_UNIF, dataset_id: 7개 데이터셋, selection_reason: "현재 채택 조건, PrivTree release 공유", source_ref: results/exp170_privtree_full_tree_atoms/evaluation}
  - {baseline_id: PT32, experiment_id: EXP-149, condition_id: PT_UNIF, dataset_id: 7개 데이터셋, selection_reason: "논문형 AIM+PrivTree baseline(참고)", source_ref: results/exp149_aim_privtree_baseline/evaluation}

evaluation:
  protocol_id: EXP-175 verdict
  protocol_ref: results/exp175_full_nocov_late/protocol.json
  metric_definitions_ref: scripts/exp149_evaluate.py
  sampling_rules_ref: results/exp114_five_dataset_benchmark/protocol.json
  baseline_comparisons:
    - {condition_id: F_RAG, baseline_id: FULL, compatibility: comparable, reason: "같은 분할·입력·release·평가기·복원 seed, AIM 설정만 다름", evidence_ref: results/exp175_full_nocov_late/protocol.json}
    - {condition_id: F_NOLATE, baseline_id: FULL, compatibility: comparable, reason: "같은 분할·입력·release·평가기·복원 seed, AIM 설정만 다름", evidence_ref: results/exp175_full_nocov_late/protocol.json}

versions:
  execution_code_commit: null
  frozen_source_manifest_ref: results/exp175_full_nocov_late/freeze_record.json

artifacts:
  results_root: results/exp175_full_nocov_late
  run_manifest_ref: results/exp175_full_nocov_late/supervisor_status.json
  run_metadata_pattern: "results/exp175_full_nocov_late/{F_RAG,F_NOLATE}/runs/<ds>/{PT_UNIF,PT_MID}/rep<r>/run_metadata.json"
  evaluation_results_pattern: "results/exp175_full_nocov_late/{F_RAG,F_NOLATE}/evaluation/<ds>/{PT_UNIF,PT_MID}/rep<r>/flat_metrics.json"
  completion_ref: results/exp175_full_nocov_late/summary/verdict.json
  execution_logs_pattern: "results/exp175_full_nocov_late/logs/*.log"
---

# EXP-175 · FULL + COVERAGE·DEFER 제거 + LATE(RAG) / LATE 없음 — 최종 방법 후보 확인

| 항목 | 내용 |
|---|---|
| **기간** | 2026-11-21 ~ 11-22 (KST) |
| **상태** | ✅ 완료 (생성 70/70 · 평가 140/140 · 실패 0). 최종 선택(F_RAG / F_NOLATE)은 등록 규칙상 사용자 결정 |
| **데이터셋** | ACS Mobility CA · Default · Bank · Adult · Shoppers · MAGIC · Housing (EXP-149 입력·분할 그대로) |
| **생성 모델** | EXP-170 FULL(PrivTree 전체 행 + 특수값 칸 + 해상도 32/16/8 선택 AIM)에서 COVERAGE·DEFER 끔. F_RAG = LATE(RAG 47쌍), F_NOLATE = LATE 없음 |
| **평가 모델** | 기존 XGB·RF TSTR, eval 파이프라인(EXP-149 평가기) 그대로 |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | 두 조건 모두 FULL을 대체할 수 있다(Q1 F_RAG vs FULL 0:1 R2 → 채택 조건 충족, Q3 F_NOLATE vs FULL 2:0 R1). LATE 여부(Q2 F_NOLATE vs F_RAG 1:1 R2)는 결정되지 않아 사용자 결정. PT32 대비 F_NOLATE 11:1 R1, F_RAG 11:3 R2 |

---

## 1. 왜 했나

- 사용자 요청(2026-11-21): "late 넣고(llm,rag 버전), privtree에 특수값, coverage_defer 빼고, 해상도 여러개인 버전" → 두 조건 제안 → "둘 다 진행해봐".
- 지금 채택 조건 FULL(EXP-170)은 EXP-165 PTRES를 이어받아 COVERAGE 0.5·DEFER on·수동 37쌍 LATE를 그대로 갖고 있다. 이 조합(FULL + 두 장치 제거 + RAG LATE)은 아직 돌린 적이 없다.

| 이전 실험의 결과 / 질문 | 이번 실험에서의 대응 |
|---|---|
| EXP-167·171: COVERAGE·DEFER 일관된 이득 없음, 제거해도 손해 없음(A−REF 1:0:20) — 단, FULL 위에서는 미확인 | FULL에서 두 장치를 끈다 |
| EXP-171·173: RAG 47쌍 ≈ 수동 37쌍, 사전정보 방식보다 LATE가 같거나 나음 | F_RAG: LATE 목록을 RAG 47쌍으로 |
| EXP-172: LATE 효과가 데이터셋마다 반대(Shoppers 유리, Housing 불리) | F_NOLATE: LATE·예약 예산 없이 같은 FULL |
| EXP-170 FULL의 Shoppers wsd3 악화(빈 꼬리 칸 질량) | 이번 실험의 대상 아님(감시 지표로만 봄) |

---

## 2. 설정 한눈에 보기

### 2.1 데이터셋·분할

EXP-149 / EXP-170과 같은 입력(`results/exp139_atom_coverage_defer/protocol.json` bindings). Train으로만 생성, Privacy Holdout·Test는 평가에만. 합성 행 수·공통 N은 EXP-170 protocol 그대로(ACS 64000, Default 24000, Bank 36000, Adult 40000, Shoppers 10000, MAGIC 15000, Housing 16000).

### 2.2 조건

| 조건 | PrivTree·특수값 | 해상도 | COVERAGE | DEFER | LATE 목록 | 예산 (ρ 비율) |
|---|---|---|---|---|---|---|
| FULL (EXP-170, 대조) | 전체 행 + 특수값 칸 | 32/16/8 선택 | 0.5 | on | 수동 37쌍 | 특수값 1% + PrivTree 9% + AIM 85.5% + LATE 예약 4.5% |
| **F_RAG** | 같은 release 재사용 | 같음 | 0 | off | RAG 47쌍 (EXP-169 v2, EXP-171 B와 같은 목록) | 같음 |
| **F_NOLATE** | 같은 release 재사용 | 같음 | 0 | off | 없음 | 특수값 1% + PrivTree 9% + AIM 90% |

RAG 후보 수: ACS 12, Default 12, MAGIC 8, Bank 5, Shoppers 5, Housing 5, Adult 0.

### 2.3 모델·실행

| 항목 | 설정 |
|---|---|
| 재사용 | EXP-170 DP release(특수값 선택 + PrivTree) rep0–4를 데이터셋·반복별로 그대로 사용 (EXP-171이 EXP-165 release를 재사용한 방식) |
| 새로 하는 것 | AIM 학습 70회(2조건 × 7 × 5), 비밀 난수 OS entropy·미저장 |
| 코드 | `scripts/exp175_common.py`, `exp175_entry.py`, `exp175_setup.py`, `exp175_supervise.py`, `exp175_summary.py`. EXP-168/170 코드는 수정하지 않고 프로세스 안에서 경로·설정만 바꿈 |
| 하이퍼파라미터 | max_model_size 80, max_iters 1000, 해상도 32/16/8, LATE 16칸 (EXP-170과 같음) |
| 복원 | PT_UNIF(주), PT_MID(참고), 공개 seed 1700000 + rep (EXP-170과 같음) |
| 자원 | CPU 32–63, 8작업 × 4코어, GPU 미사용. CPU 0–31은 EXP-174가 사용 |
| 순서 | Housing rep0 두 조건(5회에 포함) 통과 후 나머지. 생성 실패 시 새 비공개 시작 중단, 자동 재시도 없음 |

### 2.4 평가지표와 사전 판정 규칙 (비공개 실행 전 고정, `protocol.json` verdict)

| 질문 | 비교 (PT_UNIF, 21칸) | 규칙 |
|---|---|---|
| Q1 (주) | F_RAG vs FULL | R1이거나, R2이면서 나쁨 ≤ 2이면 F_RAG 채택, 아니면 FULL 유지 |
| Q2 | F_NOLATE vs F_RAG | R1 → LATE 제거, R3 → LATE 유지, R2 → 이 실험으로 결정 안 함(사용자 결정) |
| Q3 | F_NOLATE vs FULL | Q1과 같은 채택 규칙 |
| Q4 (참고) | 두 조건 vs PT32(EXP-149) | 판정 없음 |

- 21칸 = 7개 데이터셋 × {XGB 공통 N PR-AUC (Housing RMSE), wsd3, Spearman 오차}. EXP-149 이름표(R1: 좋음 > 나쁨이고 나쁨 ≤ 2, R3: 나쁨 > 좋음 + 2, 나머지 R2). 독립 bootstrap 10,000회(seed 175000). 종합 점수 없음.
- 감시 지표: 특수값 비율 오차, Shoppers wsd1·wsd3, LATE 측정·제외 쌍 수, 구성요소별 ρ. Privacy(MIA)는 보조 진단.

---

## 3. 한 일 (타임라인)

| 날짜 (KST) | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-11-21 | 등록(최상위·조건별 protocol) | `exp175_setup.py setup` | `results/exp175_full_nocov_late/protocol.json`, `F_RAG/`, `F_NOLATE/` | ✅ |
| 2026-11-21 | 실행 관리기 자체 점검 | `exp175_supervise.py self-test` | — | ✅ |
| 2026-11-21 | 공개 fixture 생성 14건 (1차) | `exp175_setup.py public` | `tests/public_generation/` | ❌ 11/14 후 중단: 명령에 건 30분 시간 제한(SIGTERM, 코드 오류 아님). 중단된 F_NOLATE/Shoppers 부분 출력은 `tests/public_generation_interrupted/`에 보존 |
| 2026-11-21 | 공개 fixture 이어서 실행 (통과 11건 재사용, 3건 새로) | `exp175_setup.py public` (재개 기능 추가, 생성 코드 무변경) | `tests/public_generation.json`, `tests/public_run2.log` | ✅ 14/14 |
| 2026-11-21 | 요약 자체 점검 | `exp175_summary.py --self-test` | `tests/summary_selftest*` | ❌→✅ 1차 `tabulate` 미설치로 실패(텍스트 표로 교체), 2차에서 Q2=R2일 때 최종 판정을 F_RAG로 자동 선택하던 오류 발견 → 등록 규칙대로 "사용자 결정"으로 수정, 3차 통과. 이전 출력 보존 |
| 2026-11-21 | 동결 (생성 269파일·전체 423파일 hash) · 승인 기록 | `exp175_setup.py freeze / authorize` | `freeze_record.json`, `authorization_private.json` | ✅ 비공개 질의 0회 상태에서 동결 |
| 2026-11-21 | 본 실행 시작 (Housing rep0 두 조건 파일럿부터) | `exp175_supervise.py run` | `supervisor_status.json`, `progress.md`, `logs/` | ✅ 21:26 시작 |
| 2026-11-21 21:45 | 파일럿 Housing rep0 두 조건 생성 통과 → 나머지 시작 | 〃 | `F_*/runs/california_housing/PT_UNIF/rep0/ablation_check.json` | ✅ F_RAG 17.6분·31라운드·ε 0.976 (RAG 후보 5쌍 중 3쌍은 AIM이 이미 측정, 2쌍 AveBedrms×AveOccup·HouseAge×MedInc는 모델 크기 상한으로 LATE 제외 → LATE 측정 0, 예약 ρ 0.0011 미사용), F_NOLATE 20.5분·35라운드·ε 1.000 |

| 2026-11-22 07:49 | 생성 70 · 평가 140 · 요약 | `exp175_supervise.py run` → `exp175_summary.py` | `summary/` (verdict.json, report.md, contrasts.csv, mechanism.csv, per_run.csv, mean_sd.csv) | ✅ 실패 0, 자동 재시도 0 |

---

## 4. 결과

수치 출처: `results/exp175_full_nocov_late/summary/verdict.json`, `report.md`, `per_run.csv`, `mechanism.csv`. 21칸 = 7개 데이터셋 × {XGB(Housing은 RMSE), wsd3, Spearman 오차}, 독립 bootstrap 10,000회(seed 175000), EXP-149 이름표 규칙.

### 4.1 사전 판정 (좋음 / 나쁨 / 구분 안 됨)

| 질문 | 비교 | PT_UNIF (주) | PT_MID (참고) | 등록 규칙 적용 |
|---|---|---|---|---|
| Q1 | F_RAG vs FULL | 0 / 1 / 20 **R2** | 0 / 1 / 20 R2 | R2·나쁨 1 ≤ 2 → **F_RAG 채택 조건 충족** |
| Q2 | F_NOLATE vs F_RAG | 1 / 1 / 19 **R2** | 1 / 0 / 20 R1 | 주 비교 R2 → **LATE 여부 결정 안 됨(사용자 결정)** |
| Q3 | F_NOLATE vs FULL | 2 / 0 / 19 **R1** | 2 / 0 / 19 R1 | **F_NOLATE 채택 조건 충족** |
| Q4a | F_RAG vs PT32 (참고) | 11 / 3 / 7 R2 | 11 / 4 / 6 R2 | — |
| Q4b | F_NOLATE vs PT32 (참고) | 11 / 1 / 9 **R1** | 11 / 2 / 8 R1 | — |

`verdict.json` decision: `Q1_adopt_F_RAG_over_FULL=true`, `Q3_adopt_F_NOLATE_over_FULL=true`, `Q2_LATE="not decided (R2): user decision"`, `final="user decision (F_RAG or F_NOLATE)"`.

구분된 칸 (PT_UNIF, 차이 = 앞 조건 − 뒤 조건, 95% 구간):

| 질문 | 칸 | 차이 [구간] | 결과 |
|---|---|---|---|
| Q1 | ACS XGB | −0.0028 [−0.0052, −0.0002] | F_RAG 나쁨 |
| Q2 | Bank XGB | −0.0105 [−0.0210, −0.0006] | F_NOLATE 나쁨 |
| Q2 | Housing wsd3 | −0.958 [−1.611, −0.402] | F_NOLATE 좋음 |
| Q3 | Default XGB | +0.0106 [+0.0026, +0.0192] | F_NOLATE 좋음 |
| Q3 | Housing wsd3 | −1.596 [−2.722, −0.517] | F_NOLATE 좋음 |

### 4.2 5회 평균 (PT_UNIF)

| 데이터셋 | 지표 | FULL | F_RAG | F_NOLATE | PT32 |
|---|---|---:|---:|---:|---:|
| ACS | XGB / wsd3 / Spear | 0.8713 / 0.0355 / 0.0221 | 0.8686 / 0.0344 / 0.0233 | 0.8706 / 0.0354 / 0.0221 | 0.8727 / 0.0321 / 0.0530 |
| Adult | XGB / wsd3 / Spear | 0.7562 / 0.0414 / 0.0381 | 0.7585 / 0.0405 / 0.0365 | 0.7598 / 0.0407 / 0.0373 | 0.7520 / 0.0410 / 0.0398 |
| Bank | XGB / wsd3 / Spear | 0.3483 / 0.0423 / 0.0343 | 0.3532 / 0.0429 / 0.0346 | 0.3427 / 0.0433 / 0.0329 | 0.3569 / 0.0487 / 0.0460 |
| Default | XGB / wsd3 / Spear | 0.4961 / 0.0599 / 0.0659 | 0.5022 / 0.0568 / 0.0687 | 0.5067 / 0.0598 / 0.0651 | 0.4741 / 0.0737 / 0.2036 |
| Shoppers | XGB / wsd3 / Spear | 0.6026 / 0.3153 / 0.0517 | 0.6311 / 0.2891 / 0.0555 | 0.6299 / 0.2559 / 0.0589 | 0.5279 / 0.2859 / 0.2690 |
| MAGIC | XGB / wsd3 / Spear | 0.9120 / 0.0528 / 0.0387 | 0.9093 / 0.0556 / 0.0387 | 0.9108 / 0.0548 / 0.0378 | 0.9104 / 0.0768 / 0.1787 |
| Housing | RMSE / wsd3 / Spear | 0.6744 / 2.0611 / 0.0526 | 0.6680 / 1.4226 / 0.0465 | 0.6755 / 0.4651 / 0.0480 | 0.9828 / 0.3592 / 0.1321 |

XGB는 PR-AUC 계열(xgb_cn, 높을수록 좋음), RMSE·wsd3·Spear 오차는 낮을수록 좋음. MIA(mia_cn_max)는 모든 조건 0.497–0.513으로 차이 없음(`report.md`).

Housing wsd3 반복별 (`per_run.csv`): FULL 1.45 / 1.07 / 3.72 / 3.33 / 0.73, F_RAG 1.07 / 1.16 / 2.59 / 1.35 / 0.94, F_NOLATE 0.13 / 0.26 / 0.37 / 1.12 / 0.45, PT32 0.07 / 1.37 / 0.09 / 0.13 / 0.14.

### 4.3 기전 (`mechanism.csv`, PT_UNIF run 5회 평균)

| 데이터셋 | F_RAG 라운드 / LATE 측정 / 모델 크기로 제외 / ε 상한 | F_NOLATE 라운드 / ε 상한 |
|---|---|---|
| ACS | 70.0 / 3.4 / 0.8 / 1.000 | 70.8 / 1.000 |
| Adult | 34.8 / 0 (RAG 후보 0) / 0 / 0.976 | 35.0 / 1.000 |
| Bank | 51.0 / 1.4 / 0 / 1.000 | 55.0 / 1.000 |
| Default | 56.0 / 0 / 0.4 / 0.976 | 56.6 / 1.000 |
| Shoppers | 28.6 / 1.6 / 0.2 / 1.000 | 31.4 / 1.000 |
| MAGIC | 32.8 / 1.2 / 0 / 1.000 | 35.4 / 1.000 |
| Housing | 30.2 / 0.2 / 1.8 / 0.981 | 31.0 / 1.000 |

F_RAG에서 LATE로 실제 측정된 쌍은 데이터셋당 평균 0–3.4개다. 나머지 RAG 후보는 AIM이 본선택에서 이미 측정했거나 모델 크기 상한으로 빠졌다. LATE가 하나도 측정되지 않으면 예약 ρ(4.5%)가 쓰이지 않아 ε 상한이 1보다 낮다(Adult·Default 0.976, Housing 0.981).

## 5. 관찰 · 해석

**관찰**
- COVERAGE·DEFER를 꺼도 FULL보다 나빠지지 않았다(Q1 나쁨 1칸, Q3 나쁨 0칸). EXP-167·171의 "제거해도 손해 없음"이 FULL 위에서도 같았다.
- F_NOLATE는 FULL 대비 Default XGB·Housing wsd3 두 칸이 좋고, PT32 대비 11:1로 F_RAG(11:3)보다 나쁜 칸이 적다.
- F_RAG vs F_NOLATE는 1:1로 갈렸다. Bank XGB는 F_RAG가, Housing wsd3는 F_NOLATE가 낫다. PT_MID 복원에서는 F_NOLATE 1:0 R1이다.
- Housing wsd3는 반복 간 변동이 매우 크다(FULL 0.73–3.72). 차이는 구간상 구분되지만 몇 개 반복의 큰 값이 평균을 좌우한다.

**해석 (가설)**
- LATE가 실제로 측정하는 쌍이 적어(평균 0–3.4쌍) F_RAG와 F_NOLATE의 차이 대부분은 "LATE 예약 4.5%를 AIM 본선택에 쓰느냐"로 보인다. Housing에서 F_NOLATE가 나은 것은 EXP-172(LATE가 Housing에 불리)와 같은 방향이다.
- 이 실험만으로 LATE(문서 관계)의 효과가 있다/없다를 일반화하지 않는다. 등록 규칙상 Q2가 R2이므로 최종 선택은 사용자 결정이다.
- 판단 기준이 될 수 있는 사실: F_NOLATE는 사전 판정 두 개(Q3, Q4b)가 모두 R1이고 ε을 1까지 다 쓰며 장치가 하나 적다. F_RAG는 교수님이 권한 LLM·RAG 문서 관계 활용을 방법에 포함한다.

## 5. 관찰 · 해석

(실행 전)

## 6. 한계 · 이슈

- 같은 PrivTree release를 FULL과 공유하므로 bootstrap 구간은 독립 가정이라 보수적이다.
- RAG 47쌍은 인용·형식 검증을 통과한 후보이며 의미 타당성이 모두 확정된 목록은 아니다(EXP-171 6장).
- 출력마다 (1, 1e-6)-DP. 여러 조건·반복·이전 실험 출력을 함께 공개하면 비용이 합성된다(공동 ε=1 아님).
- 같은 7개 개발 데이터셋이므로 새 데이터 일반화·SOTA를 주장하지 않는다.

## 7. 다음 단계

- 사용자 결정: 최종 방법을 F_RAG와 F_NOLATE 중 무엇으로 할지(Q2 R2).
- 사용자 계획(2026-11-21): 선택된 버전에 고차원(3-way 후보 + 수치 축 압축)을 더하는 실험.
- Housing wsd3의 큰 반복 간 변동 원인(꼬리 칸·복원) 확인은 미정.

## 8. 재현 정보

- 프로토콜: `results/exp175_full_nocov_late/protocol.json`, `F_RAG/protocol.json`, `F_NOLATE/protocol.json`
- 동결: `freeze_record.json` (소스·입력·EXP-170 release·대조 결과 hash), 승인: `authorization_private.json`
- 실행 상태: `supervisor_status.json`, `progress.md`, `logs/`
- 각 run: `run_metadata.json`, `accounting.json`, `ablation_check.json`(조건 상태·LATE 규칙·예산 항등식 검사)
