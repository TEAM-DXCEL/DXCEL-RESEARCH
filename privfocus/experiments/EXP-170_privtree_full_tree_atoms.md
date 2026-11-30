---
metadata_schema_version: 1
experiment_id: EXP-170
title: "특수값 칸 변형: PrivTree는 전체 행으로 만들고 특수값(0·−1)만 칸에서 떼어 내기"
performer: null
created_at: "2026-11-19T20:30:00+09:00"
design_status: registered
objective: "EXP-168에서 특수값 행을 트리 입력에서 빼자 0 근처 분할이 거칠어져 Default·Shoppers wsd3가 나빠졌다는 가설을 확인하고, 0 비율 보존과 PTRES의 분포 품질을 함께 얻을 수 있는지 본다"
change_reason: "EXP-168 사후 진단: Shoppers PrivTree 칸 32 → 13–24, Default BILL_AMT1 1-way WD 0.0017 → 0.0055. PrivTree 깊이 감점 때문에 0 행을 빼면 0 근처 세밀 분할이 사라진 것으로 추정"

lineage:
  previous_experiment_ids: [EXP-168, EXP-165]
  relations:
    - {experiment_id: EXP-168, condition_id: PT_ATOM, relation_type: base_one_change, evidence_ref: "scripts/exp168_entry.py, exp168_atoms.py (무수정 사용, release만 교체)"}
    - {experiment_id: EXP-165, condition_id: PTRES, relation_type: comparison, evidence_ref: "results/exp165_privtree_resolution_selection"}

changes:
  - {condition_id: PT_FULL, parameter: "PrivTree 입력", before: "특수값이 아닌 행만, θ = n_c / (32 − 특수값 칸 수)", after: "열의 전체 행, θ = 공개 n / (32 − 특수값 칸 수); 트리 뒤 특수값만으로 이루어진 정수 칸은 이웃 칸과 병합", reason: "0 근처 세밀 분할 유지", evidence_ref: "EXP-168 5.3절"}

datasets:
  - {dataset_id: "adult, default_credit, bank_marketing, shoppers, magic, acs_mobility_ca, california_housing", dataset_version: "EXP-149·164·165·168과 같은 AIM baseline 입력", split_id: "EXP-022 / EXP-114", split_manifest_ref: results/exp139_atom_coverage_defer/protocol.json, preprocessing_version: "실행마다 특수값 확인 + PrivTree(전체 행)로 DP 구간화 (표현 예산 10%)"}

conditions:
  - {condition_id: PT_FULL, model: "exp170_atoms.release + exp168_entry(무수정) + exp165_mechanism.ResolutionAIM", planned_repetitions: 5, planned_dp: {epsilon: 1.0, delta: 1.0e-6, note: "새 DP 실행 35개(7 × 5): 특수값 확인 1% + PrivTree 9% + 기전 90%"}}

evaluation:
  protocol_id: "EXP-149·164·165·168과 같음 (exp149_evaluate)"
  protocol_ref: results/exp170_privtree_full_tree_atoms/protocol.json

artifacts:
  results_root: results/exp170_privtree_full_tree_atoms
---

# EXP-170 · 특수값 칸 변형 — PrivTree는 전체 행으로, 특수값만 떼어 내기

| 항목 | 내용 |
|---|---|
| **기간** | 2026-11-19 ~ (UTC) |
| **상태** | ✅ 완료 (2026-11-20 03:53 KST) |
| **데이터셋** | Adult, Default, Bank, Shoppers, MAGIC, ACS, Housing (EXP-149·165·168과 같은 입력·분할) |
| **생성 모델** | 특수값 확인(EXP-168) + PrivTree(전체 행) + ResolutionAIM(EXP-165) |
| **평가 모델** | EXP-149·165·168과 같음 (`exp149_evaluate`) |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | 사전 판정 R1(PTRES 대비 2:1:18) → 사전 규칙상 "채택". 특수값 비율 오차가 5개 데이터셋에서 PTRES보다 크게 줄고(Shoppers 0.349 → 0.012) EXP-168 수준을 유지하며, EXP-168의 Default 손실은 회복됐다(wsd3 0.087 → 0.060, 가설 확인). Shoppers wsd1·wsd3 악화(0.165 → 0.315)는 남았고, 사후 분석상 원인은 트리 입력이 아니라 0 비율이 큰 열의 빈 꼬리 칸 질량이다 |

---

## 1. 왜 했나

사용자 요청(2026-11-19): EXP-168 결과 설명 뒤 "그 실험 진행해줘".

- EXP-168(PTRES + 특수값 칸)은 0 비율을 거의 정확히 맞췄지만(Shoppers SpecialDay 0.000 → 0.893), Default·Shoppers wsd3가 나빠져 사전 규칙상 채택되지 않았다(2:3:16 R2).
- EXP-168 사후 진단과 가설(5.2·5.3절): PrivTree는 깊이마다 행 수백 개 규모의 감점을 받는다. PTRES에서는 0에 몰린 질량이 0 근처를 깊게 쪼개 작은 값도 세밀하게 표현했는데, 0 행을 트리 입력에서 빼자 그 분할이 사라졌다(Shoppers 칸 32 → 13–24).
- 이 실험은 트리는 PTRES처럼 전체 행으로 만들고, 그다음 특수값만 전용 칸으로 떼어 낸다. 가설이 맞다면 0 비율은 EXP-168처럼, 나머지 분포는 PTRES처럼 나와야 한다.

## 2. 설정 한눈에 보기

### 2.1 바꾼 것과 그대로 둔 것

| 항목 | PTRES (EXP-165) | ATOM (EXP-168) | **FULL (EXP-170)** |
|---|---|---|---|
| 특수값 확인 | 없음 | 결합 Gaussian 개수, ρ 1%, zσ | 같음 (EXP-168 코드) |
| PrivTree 입력 | 전체 행 | 특수값이 아닌 행 | **전체 행** |
| PrivTree 칸 수 상한 · θ | 32 · 공개 n / 32 | 32 − 칸 수 · n_c / (32 − 칸 수) | **32 − 칸 수 · 공개 n / (32 − 칸 수)** |
| 트리 뒤 처리 | — | — | **특수값만 담는 정수 칸(예: [0, 1))은 이웃 칸과 병합** (공개 후처리) |
| PrivTree 예산 | ρ 10% | ρ 9% | ρ 9% |
| 기전·인코딩·복원·평가 | ResolutionAIM 90% | EXP-168 | 같음 (EXP-168 코드 무수정) |

- 상태: 특수값 칸 먼저, 그다음 PrivTree 칸. 특수값과 같은 값은 특수값 칸으로, 나머지는 원래 칸으로 간다. 특수값을 포함하던 칸에는 특수값이 아닌 값만 남는다.
- 구현: `exp170_atoms.release`(EXP-168 release 복사, 바뀐 줄 `# FULL`). `exp170_common.patch`가 이 프로세스에서 `exp168_atoms.release`를 교체하고, 나머지는 `exp168_entry` 그대로다.

### 2.2 사전 판정 (private 실행 전 고정, `protocol.json`)

21칸 = 7개 데이터셋 × {XGB(Housing RMSE), wsd3, Spearman 오차}. 독립 bootstrap 95%(10,000회, seed 170000). EXP-149 이름표 규칙. 칸 안 균등 복원끼리.

| 항목 | 내용 |
|---|---|
| Q1 주 판정 | FULL vs PTRES. 참고로 중앙값 복원끼리 |
| Q2 | FULL vs ATOM(EXP-168): 전체 행 트리가 EXP-168의 wsd3 손실(Default·Shoppers)을 없애는지 |
| Q3 · Q4 | FULL vs AMIX(EXP-161), FULL vs PT32(EXP-149) |
| 감시 지표 | 특수값 비율 오차(FULL − PTRES, FULL − ATOM), wsd1, 후보 열별 1-way WD/범위, 통과한 특수값, PrivTree 칸 수(세 조건), 병합된 칸, 복원 충돌 |
| 결정 문장 | EXP-168과 같은 규칙: Q1이 R1이면 "채택". 또는 Q1 나쁨 0칸이면서 특수값 비율 오차(FULL − PTRES)가 1개 이상 데이터셋에서 좋아지고 나빠진 곳이 없으면 "채택". 그 외 "PTRES 유지" |

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|---|
| 2026-11-19 | 번호 확인: EXP-169는 다른 세션(공개 문서 RAG 관계)이 사용 중 → EXP-170 | — | — | ✅ |
| 2026-11-19 | 구현·등록 | `scripts/exp170_*.py`, `exp170_setup.py setup` | `protocol.json` | ✅ |
| 2026-11-19 | 공개 테스트: T1 병합 규칙 6사례, T2 7개 스키마 공개 fixture로 release(전체 행 트리, 칸 수 ≤ 32 − 특수값 칸, θ, 경계, 특수값만 담는 정수 칸 없음, 예산 10%, 특수값 확인은 EXP-168과 동일). 테스트 기대값 2개를 처음에 잘못 적어(병합이 연쇄되는 경우) 실행 전에 고침 | `exp170_tests.py` | `tests/validation.json`, `logs/tests.log` | ✅ |
| 2026-11-19 | 감독 자체 검사, 요약 자체 검사(FULL 자리에 EXP-165: Q1 차이 0·"PTRES 유지", Q2 3/2·Q3 9/1·Q4 13/3으로 EXP-165·168 판정과 일치) | `exp170_supervise.py self-test`, `exp170_summary.py --self-test` | `tests/supervisor.json`, `tests/summary_selftest.json` | ✅ |

| 2026-11-19 | 공개 생성 검사 7개 통과(가상 데이터, private 접근 0): ε = 1.0, 표현 예산 ρ 10%, 특수값 칸 ↔ 정확한 값, 측정 해상도 규칙 일치 | `exp170_supervise.py public` | `tests/public_generation.json` | ✅ |
| 2026-11-19 | 동결(생성 229개·전체 558개 파일 sha) + 승인 기록(사용자 "그 실험 진행해줘") | `exp170_setup.py freeze`, `authorize` | `freeze_record.json`, `authorization_private.json` | ✅ |
| 2026-11-19 | private 실행 35개·평가 70개·요약 시작 (setsid, 작업자 7 × 4코어, CPU 0–27, 20:42 KST). 첫 공개: ACS·Default 특수값 칸은 EXP-168과 같고, PrivTree 칸은 31개 안팎(EXP-168은 Shoppers 13–24) | `exp170_supervise.py run` | `progress.md`, `supervisor_status.json`, `logs/` | ✅ |
| 2026-11-20 | 생성 35/35·평가 70/70 통과, 사전 판정 요약(03:53 KST). 실패·재시도·Traceback 없음. 회계 35개 passed, ε 상한 ≤ 1.000(최댓값 1.0000000000000004는 부동소수 반올림) | `exp170_summary.py` | `summary/{verdict.json,per_run.csv,mean_sd.csv,columns.csv,columns_mean.csv,special_cells.csv}` | ✅ |
| 2026-11-20 | 사후 분석(사용자 요청 "170 분석해봐", 사전 등록 아님): 공식 WD 방식(1,000행 최솟값·최댓값 정규화)을 Holdout으로 재현한 대리 지표, 열별 꼬리 질량, PrivTree 칸 분포. 결과·해석 작성, README 3곳 갱신(다른 세션) | `exp170_posthoc_analysis.py` (새 파일) | `posthoc_analysis/{columns_per_run.csv,columns_mean.csv,dataset_mean.csv,meta.json}` | ✅ |

## 4. 결과

출처: `results/exp170_privtree_full_tree_atoms/summary/{verdict.json,mean_sd.csv,columns_mean.csv,special_cells.csv}`. 5회 평균, 독립 부트스트랩 95%(10,000회, seed 170000). FULL = 이번 실험, PTRES = EXP-165, ATOM = EXP-168, AMIX = EXP-161, PT32 = EXP-149. 칸 안 균등 복원.

### 4.1 사전 판정

| 항목 | 좋음 / 나쁨 / 구분 안 됨 (FULL 기준) | 등급 | 판정 |
|---|---|---|---|
| **Q1 주 판정: FULL vs PTRES** | 2 / 1 / 18 | **R1** | **채택** |
| Q1 참고 (중앙값 복원끼리) | 0 / 1 / 20 | R2 | |
| Q2: FULL vs ATOM | 2 / 2 / 17 | R2 | |
| Q3: FULL vs AMIX | 9 / 0 / 12 | R1 | |
| Q4: FULL vs PT32 | 11 / 2 / 8 | R1 | |

- Q1 갈린 칸: 좋음은 ACS XGB(+0.0023 [+0.0004, +0.0040])와 Shoppers Spearman(−0.034 [−0.044, −0.025]), 나쁨은 Shoppers wsd3(+0.150 [+0.017, +0.282]).
- Q2 갈린 칸: 좋음은 Default wsd3(−0.0275 [−0.0381, −0.0189])와 MAGIC XGB(+0.0053), 나쁨은 Default Spearman(+0.0224 [+0.0092, +0.0360])과 Adult Spearman(+0.0023).
- 결정 문장의 다른 조건인 "Q1 나쁨 0칸"은 충족하지 않는다(나쁨 1칸). 그러나 Q1이 R1이라 사전 규칙상 채택이다.

### 4.2 평균 (FULL / PTRES / ATOM / PT32, 균등 복원)

| 데이터셋 | XGB ↑ (Housing RMSE ↓) | wsd1 ↓ | wsd3 ↓ | Spearman ↓ |
|---|---|---|---|---|
| ACS | 0.871 / 0.869 / 0.871 / 0.873 | 0.0112 / 0.0101 / 0.0099 / 0.0092 | 0.036 / 0.034 / 0.033 / 0.032 | 0.022 / 0.030 / 0.028 / 0.053 |
| Default | 0.496 / 0.491 / 0.502 / 0.474 | 0.0190 / 0.0186 / 0.0284 / 0.0231 | 0.060 / 0.058 / 0.087 / 0.074 | 0.066 / 0.064 / 0.043 / 0.204 |
| Bank | 0.348 / 0.343 / 0.340 / 0.357 | 0.0131 / 0.0124 / 0.0159 / 0.0156 | 0.042 / 0.041 / 0.050 / 0.049 | 0.034 / 0.039 / 0.039 / 0.046 |
| Shoppers | 0.603 / 0.634 / 0.628 / 0.528 | 0.105 / 0.054 / 0.100 / 0.093 | 0.315 / 0.165 / 0.298 / 0.286 | 0.052 / 0.086 / 0.050 / 0.269 |
| Adult | 0.756 / 0.757 / 0.760 / 0.752 | 0.0128 / 0.0117 / 0.0120 / 0.0130 | 0.041 / 0.038 / 0.040 / 0.041 | 0.038 / 0.039 / 0.036 / 0.040 |
| MAGIC | 0.912 / 0.911 / 0.907 / 0.910 | 0.0133 / 0.0157 / 0.0136 / 0.0171 | 0.053 / 0.057 / 0.053 / 0.077 | 0.039 / 0.037 / 0.036 / 0.179 |
| Housing | 0.674 / 0.679 / 0.670 / 0.983 | 0.686 / 0.733 / 0.478 / 0.114 | 2.061 / 2.202 / 1.441 / 0.359 | 0.053 / 0.047 / 0.046 / 0.132 |

MIA(공통 N 최대 AUC)는 네 조건 모두 0.497–0.513 범위다.

### 4.3 특수값과 PrivTree 칸 (감시 지표, 판정 제외)

| 데이터셋 | 특수값 비율 오차 (열 평균, FULL / ATOM / PTRES) | 통과한 특수값 칸 수 | PrivTree 칸 수 (FULL / ATOM / PTRES) | 병합된 칸 |
|---|---|---|---|---|
| Shoppers | 0.012 / 0.012 / 0.349 | 7.4 | 25.8 / 18.2 / 30.1 | 32.8 |
| Default | 0.004 / 0.004 / 0.124 | 12.0 | 31.1 / 29.6 / 32.0 | 0.2 |
| ACS | 0.002 / 0.002 / 0.112 | 3.0 | 30.7 / 31.0 / 32.0 | 0.8 |
| Adult | 0.001 / 0.002 / 0.025 | 2.0 | 28.4 / 25.3 / 32.0 | 12.4 |
| Bank | 0.002 / 0.002 / 0.018 | 3.0 | 28.1 / 30.4 / 32.0 | 16.6 |
| MAGIC · Housing | 해당 값 없음 | 0 | 30.2 · 31.5 | 0 |

- 특수값 비율 오차는 FULL − PTRES가 5개 데이터셋에서 모두 줄었다(구간 0 미포함). FULL − ATOM은 Bank만 +0.0004로 커졌다.
- wsd1은 FULL − PTRES 기준으로 ACS(+0.0011)와 Shoppers(+0.051)가 나빠졌다(구간 0 미포함). FULL − ATOM 기준으로는 Default가 좋아졌다(−0.0094).
- 복원 충돌(특수값 칸이 아닌데 특수값으로 복원되는 경우)은 칸 이동 후 남은 것이 0이다.

### 4.4 사후 분석 (사전 등록 아님, 2026-11-20)

출처: `results/exp170_privtree_full_tree_atoms/posthoc_analysis/`. 공식 WD(Tab-PE `compute_wsd`)는 열마다 기준 표본 1,000행의 최솟값·최댓값으로 [0, 1]로 정규화한 뒤 Wasserstein을 평균한다. 기준 표본(공식은 Train)을 Holdout 1,000행으로 바꾼 대리 지표로 계산했다.

| 데이터셋 | 대리 1-way WD (ATOM / FULL / PTRES) |
|---|---|
| Default | 0.033 / **0.018** / 0.018 |
| Shoppers | 0.157 / **0.153** / 0.075 |
| Bank | 0.024 / 0.026 / 0.019 |
| ACS · Adult · MAGIC | 세 조건 차이 0.001 이하 |
| Housing | 0.075 / 0.080 / 0.103 |

Shoppers에서 0 비율이 큰 다섯 열의 상태는 아래와 같다. 다섯 열은 PageValues, Informational, Administrative, Administrative_Duration, Informational_Duration이고 0 비율은 47–81%다.

| 조건 | 대리 1-way WD (다섯 열 평균) | Holdout 최댓값을 넘는 합성 행 비율 |
|---|---|---|
| PTRES | 0.127 | 0.86% |
| FULL | 0.286 | 1.22% |
| ATOM | 0.294 | 1.57% |

- 넘는 값의 크기도 다르다. Informational은 Holdout 최댓값의 66배(PTRES 29배), PageValues는 179배(PTRES 95배)까지 나왔다.
- 이 열들은 PrivTree 칸의 상당수가 Holdout 99% 분위보다 위에 있다. FULL의 Informational은 13.4칸 중 9.4칸, PageValues는 31칸 중 15.2칸이다.
- Shoppers의 측정 라운드 수(30–34), 1-way 재측정 라운드(1–3), 1-way σ(78–85)는 세 조건이 비슷했다.



## 5. 관찰 · 해석

### 관찰

- 사전 판정 R1(2:1:18)로 채택이다. 다만 18칸이 구분되지 않아 우위는 작다.
- 특수값 비율은 EXP-168처럼 거의 정확히 맞는다(Shoppers 열 평균 오차 0.349 → 0.012, Default 0.124 → 0.004, ACS 0.112 → 0.002).
- EXP-168의 Default 손실은 사라졌다. Default wsd3는 ATOM 0.087 → FULL 0.060(PTRES 0.058), 대리 1-way WD는 0.033 → 0.018(PTRES 0.018)이다.
- Shoppers 손실은 남았다. wsd1·wsd3와 대리 1-way WD가 FULL과 ATOM이 비슷하고, 둘 다 PTRES의 약 2배다. 악화는 0 비율이 큰 다섯 열에 몰려 있고, Holdout 최댓값을 넘는 꼬리 질량이 더 많고 더 멀다.
- Shoppers Spearman은 좋아졌다(0.086 → 0.052).

### 해석 (가설)

- EXP-168의 가설("0 행을 트리 입력에서 빼서 0 근처 분할을 잃었다")은 Default에서는 지지되고 Shoppers에서는 지지되지 않는다. Shoppers 손실은 트리 입력과 무관하게 특수값 칸을 두는 방식에서 생긴다.
- Shoppers 손실의 직접 원인은 빈 꼬리 PrivTree 칸에 남은 잡음 질량이다. 공식 WD는 열 범위로 정규화하므로 1–2% 행이 범위 밖 멀리 나가면 크게 커진다. EXP-165 사후 분석의 Housing AveOccup과 같은 종류의 문제다. 특수값 칸을 두면 왜 꼬리 질량이 늘어나는지는 확인하지 못했다. 측정 라운드 구성과 1-way σ는 비슷했다.
- PTRES의 낮은 Shoppers WD에는 착시가 섞여 있다. PTRES는 실수 열의 0을 균등 복원으로 0.00x 값으로 바꿔 PageValues·SpecialDay의 0 비율이 0%다(실제 77%·89%). WD는 0과 0.004의 차이를 거의 벌하지 않는다. 따라서 Shoppers에서는 WD와 특수값 비율 오차를 함께 봐야 한다.



## 6. 한계 · 이슈

- 이 실험의 동기는 EXP-168 결과를 본 뒤의 가설이다. 같은 7개 개발 데이터셋이다.
- PTRES와는 PrivTree 예산(10% vs 9%)과 칸 수 상한(32 vs 32 − 특수값 칸 수)도 다르다. EXP-168과는 트리 입력·θ·병합만 다르다.
- 소수 구간 경계로 생긴, 정수가 하나도 없는 정수 칸은 PTRES처럼 그대로 둔다.
- 결과표는 수정하지 않았다(요청 시에만).
- 사후 분석의 대리 지표는 기준 표본이 Holdout이라 공식 값과 숫자가 다르다. 경향 확인용이다.
- Shoppers 꼬리 질량이 늘어나는 기전은 확인하지 못했다.

## 7. 다음 단계 (TODO)

- [x] 구현, 등록, 공개 테스트, 감독·요약 자체 검사
- [x] 공개 생성 검사 7개, 동결, 승인 기록(사용자 "그 실험 진행해줘")
- [x] private 실행 35개 + 평가 70개, 사전 판정 요약
- [x] 문서·README 갱신, 사후 분석(11-20)
- [ ] 빈 꼬리 칸 대책 검토: 1-way 잡음 바닥 아래 칸을 0으로 두는 후처리(추가 DP 비용 없음), Shoppers·Housing에 공통 적용 가능

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| 코드 | `scripts/exp170_{common,atoms,entry,setup,supervise,tests,summary}.py` (특수값 확인·인코딩·복원·생성 `exp168_*` 무수정, 기전 `exp165_mechanism` 무수정, 평가 `exp149_evaluate` 무수정) |
| 결과 위치 | `results/exp170_privtree_full_tree_atoms/` |
| 환경 | 구간화 `.runtime/envs/dpmm`, 생성 `.runtime/envs/aim`, 평가 `.runtime/envs/privpgd`, CPU 0–27, 작업자 7 × 4코어 (GPU 미사용) |
| seed | 최종 추출·복원 공개 seed 1700000 + rep. DP 잡음은 OS 엔트로피(저장 안 함) |
| privacy 설정 | ε = 1, δ = 1e-6, 행 단위 add/remove, 특수값 확인 ρ 1% + PrivTree 9% + 기전 90%(늦은 단계 예비 5% 포함) |
