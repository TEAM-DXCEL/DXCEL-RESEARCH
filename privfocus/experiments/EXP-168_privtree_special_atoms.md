---
metadata_schema_version: 1
experiment_id: EXP-168
title: "PTRES(PrivTree + 관계 측정)에 특수값(0·−1) 전용 칸 추가 — 칸을 둘지는 DP 개수 확인으로 결정"
performer: null
created_at: "2026-11-18T17:05:00+09:00"
design_status: registered
objective: "EXP-164에서 PrivTree 구간화가 우리 표현보다 나았지만 PrivTree는 0·−1을 따로 다루지 않아 0 비율을 잃는다. PTRES에 특수값 전용 칸만 더하면 0 비율·1-way가 회복되는지, 다른 지표가 유지되는지 확인한다"
change_reason: "EXP-164 저장 출력에서 Shoppers SpecialDay·PageValues·BounceRates, Default BILL·PAY_AMT, Bank balance, ACS PINCP의 0 비율이 0에 가까웠다(2026-11-18 사후 집계). EXP-164에서 우리 표현이 이긴 칸(Default wsd3, Bank Spearman)도 이 열들과 겹친다"

lineage:
  previous_experiment_ids: [EXP-165, EXP-164, EXP-153, EXP-123, EXP-149]
  relations:
    - {experiment_id: EXP-165, condition_id: PTRES, relation_type: base_one_change, evidence_ref: "scripts/exp165_mechanism.py (무수정 사용)"}
    - {experiment_id: EXP-153, condition_id: AUTOLATE, relation_type: reuses_rule, evidence_ref: "scripts/exp153_common.py atoms_of (특수값 후보 규칙)"}
    - {experiment_id: EXP-123, condition_id: AUTO, relation_type: reuses_rule, evidence_ref: "experiments/EXP-123_dp_auto_atoms.md (z σ 임계값)"}

changes:
  - {condition_id: PT_ATOM, parameter: "수치 표현", before: "PrivTree 칸만(열당 최대 32칸, ρ 10%)", after: "DP 개수 확인을 통과한 0·−1은 전용 칸 + 나머지 행에 PrivTree(합계 최대 32칸). 확인 1% + PrivTree 9%", reason: "PrivTree가 특수값 비율을 잃음", evidence_ref: "이 문서 1장"}

datasets:
  - {dataset_id: "adult, default_credit, bank_marketing, shoppers, magic, acs_mobility_ca, california_housing", dataset_version: "EXP-149·164·165와 같은 AIM baseline 입력", split_id: "EXP-022 / EXP-114", split_manifest_ref: results/exp139_atom_coverage_defer/protocol.json, preprocessing_version: "실행마다 특수값 확인 + PrivTree로 DP 구간화 (표현 예산 10%)"}

conditions:
  - {condition_id: PT_ATOM, model: "exp168_atoms.release + exp165_mechanism.ResolutionAIM", planned_repetitions: 5, planned_dp: {epsilon: 1.0, delta: 1.0e-6, note: "새 DP 실행 35개(7 × 5): 특수값 확인 1% + PrivTree 9% + 기전 90%"}}

evaluation:
  protocol_id: "EXP-149·164·165와 같음 (exp149_evaluate)"
  protocol_ref: results/exp168_privtree_special_atoms/protocol.json

artifacts:
  results_root: results/exp168_privtree_special_atoms
---

# EXP-168 · PTRES + 특수값 전용 칸 (0·−1, DP 개수 확인)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-11-18 ~ (UTC) |
| **상태** | ✅ 완료 (2026-11-19 19:23 KST) — 생성 35/35, 평가 70/70, 사전 판정 요약 완료, 실패·재시도 0 |
| **데이터셋** | Adult, Default, Bank, Shoppers, MAGIC, ACS, Housing (EXP-149·164·165와 같은 입력·분할) |
| **생성 모델** | 특수값 확인 + PrivTree 구간화 + ResolutionAIM(EXP-165와 같음) |
| **평가 모델** | EXP-149·164·165와 같음 (`exp149_evaluate`) |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | 사전 판정 "PTRES 유지"(Q1 2:3:16 R2). 특수값 비율은 거의 정확해졌지만(Shoppers SpecialDay 0.000 → 0.893, Holdout 0.893) Default·Shoppers의 wsd3·wsd1이 나빠졌다. 특수값 행을 트리 입력에서 빼면 0 근처를 잘게 나누던 분할이 사라지는 것으로 보인다(가설) |

---

## 1. 왜 했나

사용자 대화(2026-11-18):

1. "164를 보면 우리의 구간화 방식보다 privtree가 일단 우세하잖아. 근데 privtree도 특수값을 별도로 처리하나? 만약 없다면 privtree에 특수값(0,-1 말고도)만 별도로 처리하는걸 추가하는건 어때?"
2. 공개 문서 조사 뒤 "0,-1로 하고 153처럼 하는게 낫지 않아? 추천해줘" → 추천안(열마다 DP 개수 확인 후 특수값 칸, 나머지는 PrivTree) → "진행해".

근거:

- 우리 PrivTree(`scripts/privtree_public.py`, dpmm `PrivTreeBinner`)는 공개 범위를 반씩 나누기만 하고 특수값 칸이 없다. 0은 0을 포함한 칸에 섞여 칸 안 균등·중앙값 복원에서 정확한 0으로 나오지 않는다.
- EXP-164 저장 출력의 정확한 0·−1 비율(5회 평균, 사후 집계, 새 DP 질의 없음. Holdout 값은 `results/exp153_auto_representation/posthoc/columns.csv`):

| 데이터셋 · 열 | Holdout | EXP-153 AUTOLATE (우리 표현) | EXP-164 PTMIX (균등) |
|---|---|---|---|
| Shoppers SpecialDay | 0.892 | 0.892 | 0.000 |
| Shoppers PageValues | 0.766 | 0.779 | 0.000 |
| Shoppers BounceRates | 0.441 | 0.437 | 0.000 |
| Default PAY_AMT1–6 | 0.18–0.23 | 0.17–0.24 | 0.002–0.013 |
| Default BILL_AMT1–6 | 0.07–0.13 | 0.07–0.14 | 0.000 |
| Bank balance | 0.081 | 0.078 | 0.000 |
| ACS PINCP | 0.163 | 0.160 | 0.000 |
| ACS JWMNP | 0.335 | 0.336 | 0.235 |
| Adult capital-gain | 0.917 | 0.917 | 0.760 |

  Adult capital-loss, Bank pdays·previous, ACS WKHP, Shoppers Administrative·Informational은 PrivTree에서도 유지됐다.
- EXP-164에서 우리 표현이 이긴 2칸(Default wsd3, Bank Spearman)이 0 비율을 잃은 데이터셋과 겹친다. EXP-119(잡음 없는 진단)에서도 PrivTree에 0 칸을 더하면 Adult PR-AUC가 0.770 → 0.812였다.

### 1.1 공개 문서 조사 (2026-11-18, 데이터 행 접근 없음)

| 데이터셋 | 문서 | 0·−1 외 문서에 값이 적힌 특수 코드 |
|---|---|---|
| Adult | `data/raw/adult/adult.names` | 없음 (capital-gain 99999는 문서에 없음) |
| Default | UCI 350 변수 설명 | 없음 |
| Bank | `data/raw/bank_marketing/bank-names.txt` | 없음 (pdays "−1 means client was not previously contacted"는 기본값에 포함) |
| Shoppers | UCI 468 변수 설명 | 없음 (SpecialDay는 특별일 기간 밖이면 0) |
| MAGIC | `data/raw/magic/magic04.names` | 없음 |
| Housing | sklearn `california_housing.rst` | 없음 (StatLib 원 페이지는 502로 읽지 못함) |
| ACS | 2018 ACS PUMS Data Dictionary | WKHP 99 ("99 or more usual hours"), PINCP −19998 ("Loss of $19998 or more"). JWMNP는 "Top-coded"라고만 쓰여 값 없음 |

- ACS의 0은 결측이다: folktables `np.nan_to_num(x, -1)`는 −1이 `copy` 인자로 들어가 N/A를 0으로 바꾼다(스키마 `missing_value: 0`과 일치).
- 사용자 결정: 목록은 0·−1(EXP-153 기본값)만 쓴다. 문서 코드 입력(`special_values`)은 코드에 남겨 두고 새 데이터셋 검증 때 쓴다.
- 한계: 0·−1 기본값은 이전 실험(EXP-049·050 등)에서 이 데이터셋들의 0·−1 문제를 본 뒤 정해졌을 가능성이 크고, 위 0 비율 표도 Holdout을 본 사후 집계다. 목록은 실행 중 Train에 따라 바뀌지 않으므로 DP 보장과는 무관하지만, "결과를 본 뒤 정한 목록"이라는 한계로 남긴다.

## 2. 설정 한눈에 보기

### 2.1 바꾼 것과 그대로 둔 것

| 항목 | PTRES (EXP-165) | **PT_ATOM (EXP-168)** |
|---|---|---|
| 특수값 | 없음 | **열마다 0·−1(공개 범위 안) 후보, DP 개수 확인을 통과하면 전용 칸** |
| 구간화 | PrivTree, ρ 10%, 열당 최대 32칸, θ = 공개 n / 32 | **특수값 행을 뺀 나머지에 PrivTree, ρ 9%, 칸 합계 최대 32, θ = n_c / (32 − 특수값 칸 수)** |
| 표현 예산 합계 | ρ의 10% | ρ의 10% (확인 1% + PrivTree 9%) |
| 기전 | ResolutionAIM, ρ 90% | 같음 (같은 코드) |
| 쌍 해상도 | 32·16·8칸 후보 | 같음. 특수값 칸은 어느 해상도에서도 다른 칸과 합치지 않음 (`aim_multires_exp068.coarsen`) |
| 복원 | 칸 안 균등(주) / 중앙값 | 같음. 특수값 칸은 정확한 값, 정수 칸 안에서 특수값과 겹친 값은 칸의 다른 정수로 |
| 평가 | `exp149_evaluate` | 같음 |

### 2.2 특수값 확인 (DP)

| 항목 | 내용 |
|---|---|
| 대상 열 | PrivTree 대상 수치 열(`exp131_132_atoms.eligible`, EXP-149·164·165와 같음) |
| 후보 | 열마다 0·−1 중 공개 범위 [min, max] 안의 값 (EXP-153 `atoms_of` 규칙, 스키마 `special_values` 기본값) |
| 질의 | 후보마다 그 값과 정확히 같은 Train 행 수. 모든 후보를 결합 Gaussian 질의 1회로 |
| 민감도 | 행 하나는 열마다 값이 하나라 열마다 최대 한 후보가 1 바뀜: L2² = 후보가 있는 열 수 k_a |
| 잡음 | σ² = k_a / (2 ρ_sel), ρ_sel = ρ의 1% |
| 판정 | 잡음 섞인 개수 ≥ zσ, z = √(2 ln(M/α)), M = 후보 수, α = 0.01 (EXP-123 규칙). 실제 개수 0인 후보가 하나라도 칸을 얻을 확률 ≤ 1% |
| 구간화 | 통과한 값의 행을 뺀 나머지에 PrivTree. θ는 EXP-149 규칙(n / 칸 수)을 나머지 행에 적용: n_c = max(공개 n − 통과한 잡음 개수 합, 공개 n / 32), 칸 수 32 − 특수값 칸 수. n_c는 앞 단계 DP 출력의 후처리 |
| 상태 순서 | 특수값 칸 먼저(오름차순), 그다음 PrivTree 칸 |

임계값 예 (공개 테스트, 공개 n 기준): Shoppers σ 143행·임계 533행(공개 n 9,864의 약 5%), Default σ 170·임계 661, Bank σ 101·임계 367, ACS σ 78·임계 272, Adult σ 91·임계 314, MAGIC σ 143·임계 543.

### 2.3 사전 판정 (private 실행 전 고정, `protocol.json`)

21칸 = 7개 데이터셋 × {XGB(Housing RMSE), wsd3, Spearman 오차}. 독립 bootstrap 95%(10,000회, seed 168000). 이름표는 EXP-149 규칙(R1: 좋음 > 나쁨 그리고 나쁨 ≤ 2, R3: 나쁨 > 좋음 + 2, 그 외 R2). 주 비교는 칸 안 균등 복원끼리.

| 항목 | 내용 |
|---|---|
| Q1 주 판정 | PT_ATOM vs PTRES (특수값 칸만 다름). 참고로 중앙값 복원끼리 |
| Q2 | PT_ATOM vs AMIX(EXP-161, 우리 LIN/SL/AL 표현): EXP-164에서 우리 표현이 이긴 칸이 따라잡히는지 |
| Q3 | PT_ATOM vs PT32(EXP-149, AIM + PrivTree baseline) |
| 감시 지표 | 데이터셋별 특수값 비율 오차(후보 열 평균 \|합성 − Holdout\|), wsd1, 후보 열별 1-way Wasserstein/범위, 실행별 통과한 특수값, PrivTree 칸 수, 복원 충돌 |
| 결정 문장 | Q1이 R1이면 "채택". 또는 Q1 나쁨 0칸이면서 특수값 비율 오차가 구간 0 미포함으로 좋아진 데이터셋이 1개 이상이고 나빠진 데이터셋이 없으면 "채택". 그 외 "PTRES 유지" |

- EXP-165를 "7개 개발 데이터셋에서의 마지막 방법 변경"으로 등록했으나, 사용자 요청으로 표현을 다시 연다(2026-11-18).

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|---|
| 2026-11-18 | 사후 집계: EXP-164 저장 출력의 0·−1 비율 (새 DP 0) | scratchpad 일회성 스크립트 | 1장 표 | ✅ |
| 2026-11-18 | 공개 문서 조사 (데이터 행 접근 없음) | — | 1.1절 | ✅ |
| 2026-11-18 | 구현: 특수값 확인 + PrivTree(`exp168_atoms.py`), 진입점(`exp168_entry.py`, 생성은 `exp164_entry.generate` 복사 + `# ATOM` 표시), 등록·감독·요약·테스트 | `scripts/exp168_*.py` | — | ✅ |
| 2026-11-18 | 등록(`protocol.json`) | `exp168_setup.py setup` | `protocol.json` | ✅ |
| 2026-11-18 | 공개 검사 1차 실패: 생성 사본 동일성 검사에서 `synthetic_discrete.csv.gz`의 sha만 다름. gzip 헤더의 기록 시각 때문(합성 CSV 두 개는 같음) → 압축 해제 내용 비교로 테스트만 수정 | `exp168_tests.py` | `logs/tests_attempt1.log`, `tests/generation_copy_attempt1/` | ❌ |
| 2026-11-18 | 공개 검사 통과: T1 후보 = EXP-153 규칙(7개 스키마), 행 1개 추가 시 열마다 최대 1후보 1 변화·L2² ≤ k_a, σ·임계값·예산 합 10%. T2 특수값 없으면 인코딩·복원이 EXP-149 함수와 비트 단위로 같음, 있으면 특수값 칸 ↔ 정확한 값, 칸 상태는 칸 안·특수값 아님(정수 경계 사례 포함). T3 모든 (쌍, 해상도) 후보에서 특수값 칸이 따로 남고 칸 수 min(상태, L), 민감도 1. T4 특수값 없는 공개로 EXP-165 생성과 합성표 동일(MAGIC·Housing) | `exp168_tests.py` | `tests/validation.json`, `logs/tests_attempt2.log` | ✅ |
| 2026-11-18 | 감독 자체 검사(승인 없이는 거부), 요약 자체 검사(PT_ATOM 자리에 EXP-165를 넣으면 차이 0, 결정 "PTRES 유지"; Q2 9/1 R1·Q3 13/3 R2로 EXP-165 판정 수치 재현) | `exp168_supervise.py self-test`, `exp168_summary.py --self-test` | `tests/supervisor.json`, `tests/summary_selftest.json` | ✅ |
| 2026-11-18 | 공개 생성 검사 7개 통과(가상 데이터, private 접근 0): ε = 1.0, 표현 예산 ρ 10%(확인 1% + PrivTree 9%), 특수값 칸 ↔ 정확한 값, 칸 상태에 특수값 없음, 상태 수 ≤ 32, 모든 측정이 등록된 해상도 규칙과 일치. fixture는 수치 열 절반을 최솟값으로 두므로 최솟값이 0인 열은 모두 0 칸을 얻음 | `exp168_supervise.py public` | `tests/public_generation.json`, `logs/public_generation.log` | ✅ |
| 2026-11-18 | 동결(생성 219개·전체 443개 파일 sha) | `exp168_setup.py freeze` | `freeze_record.json` | ✅ |
| 2026-11-19 | 승인 기록(사용자 "진행해") + private 실행 35개·평가 70개·요약 시작 (setsid, 작업자 7 × 4코어, CPU 0–27, 13:07 KST) | `exp168_setup.py authorize`, `exp168_supervise.py run` | `authorization_private.json`, `progress.md`, `supervisor_status.json`, `logs/` | ✅ |
| 2026-11-19 | 생성 35/35·평가 70/70 통과(19:23 KST), 사전 판정 요약(19:23 KST). 실패·재시도·Traceback 없음. 회계 35개 passed, ε 상한 0.976–1.000(최댓값 1.0000000000000004는 부동소수 반올림) | `exp168_summary.py` | `summary/{verdict.json,per_run.csv,mean_sd.csv,columns.csv,columns_mean.csv,special_cells.csv}` | ✅ |
| 2026-11-19 | 사후 진단(결과를 본 뒤, 비DP): PTRES와 PT_ATOM의 PrivTree 칸 수·0 근처 경계 수 비교(공개된 DP 출력만 읽음) | 일회성 스크립트 | 5.2절 | ✅ |

## 4. 결과

출처: `results/exp168_privtree_special_atoms/summary/{verdict.json,per_run.csv,columns_mean.csv,special_cells.csv}`. 5회 평균, 차이 구간은 독립 부트스트랩 95%(10,000회, seed 168000). 약어: ATOM = 이번 실험, PTRES = EXP-165, AMIX = EXP-161, PT32 = EXP-149. 복원은 칸 안 균등.

### 4.1 사전 판정

| 항목 | 좋음 / 나쁨 / 구분 안 됨 (ATOM 기준) | 등급 | 판정 문장 |
|---|---|---|---|
| **Q1 주 판정: ATOM vs PTRES** | 2 / 3 / 16 | **R2** | 나쁨 3칸이라 채택 조건(R1 또는 나쁨 0칸) 미충족 → **PTRES 유지** |
| Q1 참고 (중앙값 복원끼리) | 2 / 3 / 16 | R2 | |
| Q2: ATOM vs AMIX | 8 / 2 / 11 | R1 | |
| Q3: ATOM vs PT32 | 12 / 2 / 7 | R1 | (PTRES vs PT32는 13 / 3 R2) |

Q1 갈린 칸 (ATOM − PTRES):

| 데이터셋 | 지표 | 차이 [95% 구간] | ATOM 기준 |
|---|---|---|---|
| Default | wsd3 | +0.0293 [+0.0209, +0.0392] (0.058 → 0.087) | 나쁨 |
| Shoppers | wsd3 | +0.133 [+0.037, +0.245] (0.165 → 0.298) | 나쁨 |
| MAGIC | XGB | −0.0044 [−0.0083, −0.0012] | 나쁨 |
| Default | Spearman | −0.0202 [−0.0284, −0.0136] (0.064 → 0.043) | 좋음 |
| Shoppers | Spearman | −0.0358 [−0.0417, −0.0296] (0.086 → 0.050) | 좋음 |

### 4.2 평균 (ATOM / PTRES / AMIX / PT32, 균등 복원)

| 데이터셋 | XGB ↑ (Housing RMSE ↓) | wsd1 ↓ | wsd3 ↓ | Spearman ↓ |
|---|---|---|---|---|
| ACS | 0.871 / 0.869 / 0.871 / 0.873 | 0.0099 / 0.0101 / 0.0108 / 0.0092 | 0.033 / 0.034 / 0.035 / 0.032 | 0.028 / 0.030 / 0.073 / 0.053 |
| Default | 0.502 / 0.491 / 0.502 / 0.474 | 0.0284 / 0.0186 / 0.0185 / 0.0231 | 0.087 / 0.058 / 0.061 / 0.074 | 0.043 / 0.064 / 0.106 / 0.204 |
| Bank | 0.340 / 0.343 / 0.354 / 0.357 | 0.0159 / 0.0124 / 0.0166 / 0.0156 | 0.050 / 0.041 / 0.052 / 0.049 | 0.039 / 0.039 / 0.041 / 0.046 |
| Shoppers | 0.628 / 0.634 / 0.591 / 0.528 | 0.0999 / 0.0542 / 0.0801 / 0.0934 | 0.298 / 0.165 / 0.244 / 0.286 | 0.050 / 0.086 / 0.217 / 0.269 |
| Adult | 0.760 / 0.757 / 0.757 / 0.752 | 0.0120 / 0.0117 / 0.0145 / 0.0130 | 0.040 / 0.038 / 0.044 / 0.041 | 0.036 / 0.039 / 0.041 / 0.040 |
| MAGIC | 0.907 / 0.911 / 0.916 / 0.910 | 0.0136 / 0.0157 / 0.0154 / 0.0171 | 0.053 / 0.057 / 0.062 / 0.077 | 0.036 / 0.037 / 0.077 / 0.179 |
| Housing | 0.670 / 0.679 / 0.744 / 0.983 | 0.478 / 0.733 / 0.468 / 0.114 | 1.441 / 2.202 / 1.410 / 0.359 | 0.046 / 0.047 / 0.086 / 0.132 |

MIA(공통 N 최대 AUC)는 네 조건 모두 0.497–0.512다(`per_run.csv`의 `mia_cn_max`).

### 4.3 감시 지표 (판정 제외)

특수값 비율 오차(ATOM − PTRES, 후보 열 평균): ACS −0.110, Default −0.120, Bank −0.016, Adult −0.024, Shoppers −0.337 (5개 모두 구간 0 미포함으로 좋아짐), MAGIC·Housing 0(칸을 받은 열 없음). wsd1: Default +0.0098, Bank +0.0035, Shoppers +0.046 나빠짐(구간 0 미포함), 나머지 구분 안 됨.

| 열 | Holdout 0 비율 | ATOM | PTRES | 1-way WD/범위 (ATOM / PTRES) |
|---|---|---|---|---|
| Shoppers SpecialDay | 0.893 | 0.893 | 0.000 | 0.0075 / 0.0088 |
| Shoppers PageValues | 0.766 | 0.774 | 0.000 | 0.0028 / 0.0011 |
| Shoppers Informational_Duration | 0.806 | 0.796 | 0.000 | 0.0030 / 0.0023 |
| Shoppers BounceRates | 0.441 | 0.443 | 0.000 | 0.0042 / 0.0039 |
| Default BILL_AMT1 | 0.066 | 0.067 | 0.000 | 0.0055 / 0.0017 |
| Default PAY_AMT1 | 0.181 | 0.171 | 0.001 | 0.0023 / 0.0015 |
| Bank balance | 0.081 | 0.077 | 0.001 | 0.0007 / 0.0005 |
| ACS PINCP | 0.163 | 0.159 | 0.000 | 0.0009 / 0.0013 |
| ACS JWMNP | 0.335 | 0.335 | 0.201 | 0.0035 / 0.0042 |
| Adult capital-gain | 0.917 | 0.916 | 0.826 | 0.0031 / 0.0045 |

- 칸을 받은 값(5회): ACS WKHP·JWMNP·PINCP의 0(5/5), Default BILL_AMT1–6·PAY_AMT1–6의 0(5/5), Bank balance 0·pdays −1·previous 0, Adult capital-gain·capital-loss 0, Shoppers 7–8열의 0. MAGIC·Housing은 0개. Holdout 0 비율이 0인 열(Adult·Bank age, Housing 전체 등)은 한 번도 칸을 받지 않았다.
- 복원 충돌(정수 칸 안에서 특수값과 겹친 값)은 대부분 옮겨졌고, 칸에 다른 정수가 없어 남은 경우는 Bank rep0 25행, Shoppers rep0 76행·rep3 20행이다.

## 5. 관찰 · 해석

### 5.1 관찰

- 특수값 비율은 거의 Holdout 수준으로 회복됐다(5개 데이터셋 구간 0 미포함). EXP-164에서 0이던 Shoppers SpecialDay·PageValues·BounceRates, Default BILL·PAY_AMT, Bank balance, ACS PINCP가 모두 ±0.01 안팎이다.
- 그러나 Default·Shoppers의 wsd3와 wsd1은 나빠졌다(Default wsd3 0.058 → 0.087, Shoppers 0.165 → 0.298). 열 단위로도 Default BILL_AMT1 1-way WD가 0.0017 → 0.0055, Shoppers PageValues 0.0011 → 0.0028로 커졌다. 0 비율이 맞아도 0이 아닌 값의 분포는 더 거칠어졌다.
- Spearman은 Default(0.064 → 0.043)와 Shoppers(0.086 → 0.050)에서 좋아졌다. Default XGB는 0.491 → 0.502로 올랐지만 구분되지 않는다.
- 칸을 받은 열이 없는 MAGIC·Housing에서는 PrivTree 몫이 10% → 9%로 준 것만 다르다. MAGIC XGB가 조금 낮아졌다(−0.004). Housing wsd3는 평균 2.20 → 1.44지만 반복 간 변동이 커서 구분되지 않는다.
- AMIX(우리 LIN/SL/AL 표현) 대비로는 8:2 R1로, EXP-164에서 우리 표현이 이기던 Bank Spearman은 더 이상 지지 않는다. Default wsd3는 여전히 AMIX가 낫다.

### 5.2 사후 진단 (결과를 본 뒤, 비DP, 공개된 칸 경계만 읽음)

| 열 | PTRES 칸 수 (5회) | ATOM 칸 수 (5회) | 밀집 구간 안 경계 수 (PTRES / ATOM) |
|---|---|---|---|
| Shoppers PageValues | 32 ×5 | 24, 18, 17, 15, 16 | 21–29 / 12–20 |
| Shoppers Administrative_Duration | 32 ×5 | 21, 14, 13, 17, 24 | 27–29 / 10–18 |
| Default BILL_AMT1 | 32 ×5 | 28, 30, 31, 31, 28 | 10–18 / 10–22 (−1만~10만) |
| Default PAY_AMT1 | 32 ×5 | 31, 31, 31, 31, 30 | 21–28 / 21–27 (−1만~10만) |

### 5.3 해석 (가설)

- PrivTree는 깊이마다 잡음 척도 λ = 3/ε에 비례하는 감점(δ = λ ln 2)을 받는다. 열당 ε가 0.02 안팎이라 감점이 행 수백 개 규모다. PTRES에서는 0에 몰린 큰 질량이 0 근처를 깊게 쪼개게 만들었고, 그 칸들이 0이 아닌 작은 값(작은 금액·짧은 체류 시간)도 세밀하게 표현했다. 특수값 행을 트리 입력에서 빼면 남은 질량이 작아 깊은 분할이 감점을 넘지 못한다. Shoppers에서 칸 수가 32 → 13–24로 준 것이 이와 맞는다. 0이 범위 가운데 있는 Default BILL_AMT는 칸 수는 비슷하지만 0을 사이에 둔 칸이 넓어졌을 가능성이 있다(직접 확인하지 않음).
- 따라서 이번 손실은 "특수값 칸" 자체보다 "특수값 행을 빼고 트리를 만든 것"에서 왔을 가능성이 크다. 트리는 전체 행으로 만들고 0만 그 칸에서 떼어 내는 방식이면 두 효과를 분리할 수 있다(검증 안 됨).
- Spearman 개선은 0이 정확히 표현되면서 0과 0이 아닌 값의 순서 관계가 살아난 결과로 볼 수 있다(가설).

## 6. 한계 · 이슈

- 특수값 목록(0·−1)과 이 실험의 동기는 이 7개 데이터셋의 결과를 본 뒤 정해졌다(1.1절). 일반화는 새 데이터셋에서 확인해야 한다.
- 표현 예산 안에서 PrivTree 몫이 10% → 9%로 줄었다(열당 ε가 약 5% 작아짐). 특수값 칸의 효과와 섞이지만, 기전 예산(90%)과 표현 예산 합계(10%)는 PTRES와 같다.
- 특수값이 있는 열은 PrivTree의 θ가 나머지 행 기준으로 바뀐다. 이 규칙도 특수값 칸 추가의 일부로 본다.
- 0이 범위 안에 있지만 실제로는 0인 값이 없는 열(예: Adult·Bank age, MAGIC fAsym)은 확인 단계에서 칸을 얻지 않을 것으로 예상한다(확률 ≤ 1%). 실제로 얻었는지는 `special_cells.csv`로 보고한다.
- 5.2절 진단과 5.3절 해석은 결과를 본 뒤의 것이다.
- PTRES·AMIX·PT32와는 독립 DP 잡음이다. 같은 7개 개발 데이터셋이다.
- 결과표는 수정하지 않았다(요청 시에만).

## 7. 다음 단계 (TODO)

- [x] 사후 집계, 공개 문서 조사, 구현, 등록
- [x] 공개 검사(T1–T4), 감독·요약 자체 검사
- [x] 공개 생성 검사 7개(가상 데이터로 확인 → PrivTree → 생성 → 복원), 동결
- [x] 사용자 승인 기록 (2026-11-19)
- [x] private 실행 35개 + 평가 70개, 사전 판정 요약
- [x] 문서·README 갱신
- [ ] (사용자 결정) 방법은 PTRES 유지. 후속 후보: 트리는 전체 행으로 만들고 특수값만 그 칸에서 떼어 내는 변형(5.3절)

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| 코드 | `scripts/exp168_{common,atoms,entry,setup,supervise,tests,summary}.py` (기전 `exp165_mechanism` 무수정, 평가 `exp149_evaluate` 무수정) |
| 결과 위치 | `results/exp168_privtree_special_atoms/` |
| 환경 | 구간화 `.runtime/envs/dpmm`, 생성 `.runtime/envs/aim`, 평가 `.runtime/envs/privpgd`, CPU 0–27, 작업자 7 × 4코어 (GPU 미사용) |
| seed | 최종 추출·복원 공개 seed 1680000 + rep. DP 잡음은 OS 엔트로피(Gaussian: SecretRNG, PrivTree: OpenDP Laplace, 저장 안 함) |
| privacy 설정 | ε = 1, δ = 1e-6, 행 단위 add/remove, 특수값 확인 ρ 1% + PrivTree 9% + 기전 90%(늦은 단계 예비 5% 포함). MIA는 평가기 기본 설정 |
