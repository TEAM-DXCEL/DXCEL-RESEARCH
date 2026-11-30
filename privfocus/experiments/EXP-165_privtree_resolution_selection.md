---
metadata_schema_version: 1
experiment_id: EXP-165
title: "PrivTree + 관계 측정에서 쌍 해상도를 AIM 선택으로 정하기 (32 · 16 · 8칸 후보)"
performer: null
created_at: "2026-11-17T11:00:00+09:00"
design_status: completed
objective: "EXP-164의 고정 16칸 규칙 대신, 수치×수치 쌍을 32·16·8칸 버전으로 모두 후보에 넣고 AIM의 기존 선택 기전이 쌍과 해상도를 함께 고르게 하면 더 나은지, Housing의 1-way 악화가 줄어드는지 확인한다"
change_reason: "혼합 해상도(고정 16칸)는 PPSyn 분할의 특수한 경우라 새 기법으로 주장하기 어렵다. 해상도 선택을 이미 회계된 선택 기전 안에 넣으면 추가 예산·추가 기전 없이 데이터에 맞춘 해상도를 얻는다. EXP-160·161·164에서 반복된 Housing 1-way 악화도 겨냥한다"

lineage:
  previous_experiment_ids: [EXP-164, EXP-160, EXP-147, EXP-149]
  relations:
    - {experiment_id: EXP-164, condition_id: PTMIX, relation_type: base_one_change, evidence_ref: "scripts/exp164_entry.py (무수정 재사용)"}
    - {experiment_id: EXP-147, condition_id: COVLATE, relation_type: reuses_code, evidence_ref: "scripts/exp147_mechanism.py (실행 루프 복사, 변경은 # RES 표시)"}

changes:
  - {condition_id: PTRES, parameter: "수치×수치 쌍 측정 해상도", before: "고정: 축당 최대 16칸", after: "후보: 축당 최대 32 · 16 · 8칸, AIM 선택 기전이 (쌍, 해상도)를 고름", reason: "해상도를 회계된 선택 안에서 정함", evidence_ref: "EXP-164 5장, PPSyn 검토(2026-11-16)"}

datasets:
  - {dataset_id: "adult, default_credit, bank_marketing, shoppers, magic, acs_mobility_ca, california_housing", dataset_version: "EXP-149·164와 같은 AIM baseline 입력", split_id: "EXP-022 / EXP-114", preprocessing_version: "실행마다 PrivTree로 DP 구간화 (예산 10%, 열당 최대 32칸)"}

conditions:
  - {condition_id: PTRES, model: "PrivTree(exp149_release) + exp165_mechanism.ResolutionAIM", planned_repetitions: 5, planned_dp: {epsilon: 1.0, delta: 1.0e-6, note: "새 DP 실행 35개 (7 × 5), 구간화 10% + 기전 90%, 회계는 EXP-164와 같음"}}

evaluation:
  protocol_id: "EXP-149·164와 같음 (exp149_evaluate)"
  protocol_ref: results/exp165_privtree_resolution_selection/protocol.json

artifacts:
  results_root: results/exp165_privtree_resolution_selection
---

# EXP-165 · 쌍 해상도를 AIM 선택으로 정하기 (EXP-164 위)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-11-17 (UTC) |
| **상태** | ✅ 완료 (2026-11-17 17:20 KST) |
| **데이터셋** | Adult, Default, Bank, Shoppers, MAGIC, ACS, Housing |
| **생성 모델** | PrivTree 구간화 + ResolutionAIM (CoverageLateAIM에 해상도 후보 추가) |
| **평가 모델** | EXP-149·164와 같음 |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | 사전 판정 R1 "효과 있음"(PTMIX 대비 9:1:11). 쌍 해상도를 AIM 선택에 맡기면 주로 8칸 후보가 골라져 수치×수치 쌍을 더 많이 재고, Spearman·Shoppers·Housing RMSE가 좋아진다. 대가는 Default XGB 하락과 Housing 1-way 악화 지속(wsd3 평균 1.22 → 2.20, 구간 0 포함). 사전 규칙에 따라 이 방법(PTRES)으로 고정 |

---

## 1. 왜 했나

사용자 요청(2026-11-17): "진행하면서 ppsyn도 준비해". 직전 대화에서 정한 순서(A 먼저, PPSyn 직접 비교는 그다음)에 따른 A 실험이다.

- EXP-164에서 표현은 PrivTree가 낫고, 우리 기여는 관계 측정 쪽이라는 것이 확인됐다. 그래서 A는 EXP-164(PrivTree + 우리 관계 측정) 위에 얹는다.
- 고정 16칸 규칙은 PPSyn(Information Sciences 723, 2026)의 "marginal을 거친 분할로 잰다"의 특수한 경우다. PPSyn은 분할을 실제 데이터로 정한다. 이 실험은 해상도를 AIM의 기존 선택 기전(지수 기전)이 고르게 해서, 추가 예산과 추가 기전 없이 회계 안에서 해상도를 정한다.
- EXP-160·161·164에서 쌍 측정이 늘면 1-way 재측정이 줄어 Housing wsd1·wsd3가 나빠지는 일이 반복됐다. 더 싼 8칸 후보와 더 세밀한 32칸 후보가 함께 있으면 이 교환 관계가 달라지는지도 본다.

이 실험을 마지막 방법 변경으로 한다. 이후에는 방법을 고정하고 새 데이터셋과 ε 곡선으로 검증한다.

## 2. 설정 한눈에 보기

### 2.1 바꾼 것과 그대로 둔 것

| 항목 | PTMIX (EXP-164) | **PTRES (EXP-165)** |
|---|---|---|
| 구간화 | PrivTree, ρ의 10%, 열당 최대 32칸 | 같음 (같은 코드) |
| 수치×수치 쌍 후보 | 쌍마다 1개: 축당 최대 16칸 | **쌍마다 최대 3개: 축당 최대 32 · 16 · 8칸** |
| 선택 | 지수 기전이 쌍을 고름 | **같은 지수 기전이 (쌍, 해상도)를 고름** |
| 선택 점수 | w·(집계 오차 − √(2/π)·σ·칸 수) + 가산점 | 같은 식을 후보마다 그 후보의 칸 수로 계산 |
| 모델 크기 제한·COVERAGE 가산점·annealing | 쌍 단위 | 같음 |
| 늦은 문서 쌍 | 16칸 | 16칸 (그대로) |
| 예산·회계 | PrivTree ρ + EXP-147 회계 | 같음 |

- 민감도: 행 하나를 더하면 어느 해상도의 답도 한 칸에서 1만 바뀐다. 따라서 점수의 민감도 max|w|와 선택 1회의 비용 ε²/8은 그대로다. 후보 수가 늘어도 비용은 같다.
- 칸 수가 같은 후보는 같은 질의라 하나만 둔다(예: 두 열이 모두 16칸 이하면 32칸 후보와 16칸 후보가 같다).
- 같은 쌍이 서로 다른 해상도로 여러 번 선택될 수 있다(원래 AIM도 같은 쌍을 다시 고를 수 있다).
- 구현: `exp165_mechanism.ResolutionAIM`. EXP-147 실행 루프를 그대로 복사하고 바뀐 줄에 `# RES` 표시. 해상도를 (16) 하나로 두면 EXP-164 기전과 비트 단위로 같고, (32) 하나로 두면 EXP-147 기전과 같다(공개 검사).

### 2.2 사전 판정 (private 실행 전 고정, `protocol.json`)

21칸 = 7개 데이터셋 × {XGB(Housing RMSE), wsd3, Spearman 오차}. 독립 bootstrap 95%(10,000회, seed 165000). 이름표는 EXP-149 규칙. 주 비교는 칸 안 균등 복원끼리.

| 항목 | 내용 |
|---|---|
| P3 주 판정 | PTRES vs PTMIX (구간화·기전 같음, 해상도 규칙만 다름). 참고로 중앙값 복원끼리 |
| P4 보조 | PTRES vs PT32(EXP-149), vs PT16(EXP-155), vs AMIX(EXP-161) |
| 감시 지표 | wsd1 차이, 1-way 재측정 라운드 수, 수치×수치 측정 수, 해상도별 선택 비율, 전반·후반 라운드의 평균 해상도, Housing 반복별 wsd1·wsd3 |
| 결정 문장 | P3가 R1이면 "효과 있음"(이 방법으로 고정). R3면 "효과 없음". 그 외 "판단 유보", 더 단순한 EXP-164 규칙 유지 |

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|---|
| 2026-11-17 | 등록(`protocol.json`): EXP-164 설정 + 해상도 블록 + 판정 | `exp165_setup.py setup` | `protocol.json` | ✅ |
| 2026-11-17 | 감독 자체 검사(승인 없이는 거부), 요약 자체 검사(PTRES 자리에 EXP-164를 넣으면 차이 0) | `exp165_supervise.py self-test`, `exp165_summary.py --self-test` | `tests/supervisor.json`, `tests/summary_selftest.json` | ✅ |
| 2026-11-17 | 기전 공개 검사 통과: 해상도 (16)만 두면 EXP-164 기전과 비트 단위로 같고 (32)만 두면 EXP-147 기전과 같음(MAGIC·Housing 스키마). 7개 스키마에서 후보 구조(쌍마다 서로 다른 해상도 1–3개, 독립 구현과 일치, 질량 보존)와 민감도(행 1개 추가 시 모든 후보의 답이 한 칸에서 1 변화) 확인. 후보 수: ACS 237, Default 482, Bank 156, Adult 103, Shoppers 261, MAGIC 156, Housing 117 | `exp165_tests.py` | `tests/validation.json` | ✅ |
| 2026-11-17 | 공개 생성 검사 7개 통과(가상 데이터, private 접근 0): ε ≤ 1.000, 저장된 모든 측정이 등록된 후보 중 하나, 늦은 쌍은 16칸 | `exp165_supervise.py public` | `tests/public_generation.json` | ✅ |
| 2026-11-17 | 동결(생성 211개·전체 400개 파일 sha) + 승인 기록 | `exp165_setup.py freeze`, `authorize` | `freeze_record.json`, `authorization_private.json` | ✅ |
| 2026-11-17 | private 실행 35개(PrivTree 공개 + 생성) + 평가 70개 + 요약 시작 (setsid, 작업자 7 × 4코어, CPU 36–63, 11:24 KST) | `exp165_supervise.py run` | `progress.md`, `supervisor_status.json`, `logs/` | ✅ |
| 2026-11-17 | 생성 35/35·평가 70/70 통과(17:19 KST), 사전 판정 요약(17:20 KST). 실패·재시도·Traceback 없음. 회계 70개 모두 passed, ε 상한 0.976–1.000(최댓값 1.0000000000000004는 부동소수 반올림) | `exp165_summary.py` | `evaluation/`, `summary/{verdict.json,per_run.csv,mean_sd.csv,mechanism.csv}` | ✅ |
| 2026-11-18 | 결과·해석 작성, README 3곳 갱신(감독 인계 세션) | — | 이 문서, `experiments/README.md` | ✅ |
| 2026-11-19 | 사후 분석(사용자 요청 "165 결과 분석해줘", 사전 등록 아님): 쌍 단위 Spearman 변화 분해, target 관계, 열별 1-way, 선택 해상도. 저장 출력만, 기준 Privacy Holdout | `exp165_posthoc_analysis.py` (새 파일) | `posthoc_analysis/{spearman_decomposition.csv,pairs_summary.csv,target_summary.csv,one_way_summary.csv,levels_summary.csv,*_per_run.csv}` | ✅ |

## 4. 결과

출처: `results/exp165_privtree_resolution_selection/summary/{verdict.json,per_run.csv,mean_sd.csv,mechanism.csv}`. 모든 칸 5회 평균, 차이 구간은 독립 부트스트랩 95%(10,000회, seed 165000).
약어: PTRES = 이번 실험, PTMIX = EXP-164, PT32 = EXP-149, PT16 = EXP-155, AMIX = EXP-161. 복원은 따로 적지 않으면 칸 안 균등.

### 4.1 사전 판정

| 항목 | 좋음 / 나쁨 / 구분 안 됨 (PTRES 기준) | 등급 | 판정 문장 |
|---|---|---|---|
| **P3 주 판정: PTRES vs PTMIX** | 9 / 1 / 11 | **R1** | **효과 있음 → 이 방법으로 고정** |
| P3 참고 (중앙값 복원끼리) | 8 / 1 / 12 | R1 | |
| P4: PTRES vs PT32 | 13 / 3 / 5 | R2 | 악화 3칸(ACS XGB·wsd3, Housing wsd3)으로 R1 기준 미달 |
| P4: PTRES vs PT16 | 13 / 2 / 6 | R1 | |
| P4: PTRES vs AMIX | 9 / 1 / 11 | R1 | |

### 4.2 평균 (PTRES / PTMIX / PT32 / PT16 / AMIX, 균등 복원)

| 데이터셋 | XGB ↑ (Housing RMSE ↓) | wsd1 ↓ | wsd3 ↓ | Spearman ↓ |
|---|---|---|---|---|
| ACS | 0.869 / 0.869 / 0.873 / 0.872 / 0.871 | 0.0101 / 0.0117 / 0.0092 / 0.0110 / 0.0108 | 0.034 / 0.036 / 0.032 / 0.035 / 0.035 | 0.030 / 0.029 / 0.053 / 0.052 / 0.073 |
| Default | 0.491 / 0.507 / 0.474 / 0.496 / 0.502 | 0.0186 / 0.0236 / 0.0231 / 0.0309 / 0.0185 | 0.058 / 0.072 / 0.074 / 0.088 / 0.061 | 0.064 / 0.088 / 0.204 / 0.176 / 0.106 |
| Bank | 0.343 / 0.346 / 0.357 / 0.358 / 0.354 | 0.0124 / 0.0161 / 0.0156 / 0.0223 / 0.0166 | 0.041 / 0.049 / 0.049 / 0.065 / 0.052 | 0.039 / 0.048 / 0.046 / 0.075 / 0.041 |
| Shoppers | 0.634 / 0.567 / 0.528 / 0.378 / 0.591 | 0.0542 / 0.0918 / 0.0934 / 0.1338 / 0.0801 | 0.165 / 0.279 / 0.286 / 0.400 / 0.244 | 0.086 / 0.210 / 0.269 / 0.224 / 0.217 |
| Adult | 0.757 / 0.752 / 0.752 / 0.749 / 0.757 | 0.0117 / 0.0108 / 0.0130 / 0.0134 / 0.0145 | 0.038 / 0.037 / 0.041 / 0.042 / 0.044 | 0.039 / 0.039 / 0.040 / 0.052 / 0.041 |
| MAGIC | 0.911 / 0.912 / 0.910 / 0.912 / 0.916 | 0.0157 / 0.0168 / 0.0171 / 0.0186 / 0.0154 | 0.057 / 0.064 / 0.077 / 0.065 / 0.062 | 0.037 / 0.061 / 0.179 / 0.065 / 0.077 |
| Housing | 0.679 / 0.720 / 0.983 / 0.729 / 0.744 | 0.7331 / 0.4035 / 0.1143 / 0.2168 / 0.4678 | 2.202 / 1.217 / 0.359 / 0.640 / 1.410 | 0.047 / 0.076 / 0.132 / 0.086 / 0.086 |

MIA(공통 N 최대 AUC)는 다섯 조건 모두 0.496–0.514 범위다(`mean_sd.csv`의 `mia_cn_max`).

### 4.3 갈린 칸 (P3, PTRES − PTMIX, 균등)

| 데이터셋 | 지표 | 차이 [95% 구간] | PTRES 기준 |
|---|---|---|---|
| Shoppers | XGB | +0.068 [+0.030, +0.103] | 좋음 |
| Shoppers | wsd3 | −0.114 [−0.217, −0.015] | 좋음 |
| Shoppers | Spearman | −0.124 [−0.136, −0.111] | 좋음 |
| Default | wsd3 | −0.0136 [−0.0197, −0.0072] | 좋음 |
| Default | Spearman | −0.025 [−0.035, −0.013] | 좋음 |
| Bank | Spearman | −0.0091 [−0.0122, −0.0054] | 좋음 |
| MAGIC | Spearman | −0.023 [−0.027, −0.019] | 좋음 |
| Housing | RMSE | −0.041 [−0.057, −0.025] | 좋음 |
| Housing | Spearman | −0.029 [−0.037, −0.020] | 좋음 |
| Default | XGB | −0.0155 [−0.0298, −0.0007] | 나쁨 |

P4 vs PT32 악화 3칸: ACS XGB −0.0036 [−0.0054, −0.0020], ACS wsd3 +0.0023 [+0.0008, +0.0038], Housing wsd3 +1.84 [+0.27, +3.48].

### 4.4 감시 지표 (판정 제외, PTRES − PTMIX)

| 데이터셋 | wsd1 차이 [95% 구간] | 1-way 재측정 라운드 (PTRES / PTMIX) | 수치×수치 측정 수 (PTRES / PTMIX) | 서로 다른 수치×수치 쌍 (PTRES / PTMIX) | 해상도 선택 비율 32 / 16 / 8칸 | 평균 해상도 전반 → 후반 |
|---|---|---|---|---|---|---|
| ACS | −0.0016 [−0.0028, −0.0004] 좋음 | 0.4 / 0.0 | 6.8 / 3.4 | 3.6 / 2.4 | 0 / 29 / 71% | 10.1 → 10.7 |
| Default | −0.0050 [−0.0072, −0.0028] 좋음 | 0.6 / 0.8 | 42.2 / 23.0 | 28.4 / 20.6 | 1 / 31 / 68% | 9.1 → 12.5 |
| Bank | −0.0037 [−0.0071, −0.0003] 좋음 | 0.6 / 0.6 | 2.6 / 1.0 | 2.4 / 0.0 | 0 / 0 / 100% | 8.0 → 8.0 |
| Shoppers | −0.038 [−0.072, −0.004] 좋음 | 2.4 / 2.6 | 15.2 / 5.8 | 13.2 / 5.4 | 0 / 4 / 96% | 8.0 → 8.7 |
| Adult | +0.0009 [−0.0015, +0.0030] | 1.0 / 1.0 | 2.2 / 2.0 | 1.0 / 1.0 | 0 / 7 / 93% | 8.0 → 8.8 |
| MAGIC | −0.0012 [−0.0048, +0.0029] | 1.0 / 2.2 | 28.2 / 17.8 | 17.2 / 11.4 | 0 / 19 / 81% | 8.6 → 10.5 |
| Housing | +0.33 [−0.23, +0.90] | 2.2 / 5.4 (줄어듦, 구간 0 미포함) | 30.0 / 15.2 | 19.4 / 10.0 | 0 / 10 / 90% | 8.3 → 9.3 |

Housing 반복별 wsd1 / wsd3 (균등): PTRES 0.525 / 1.571, 0.178 / 0.537, 1.499 / 4.498, 1.372 / 4.123, 0.091 / 0.283. PTMIX 0.159 / 0.489, 0.290 / 0.879, 0.137 / 0.417, 0.738 / 2.221, 0.693 / 2.080. PT32 wsd3는 5회 중 4회가 0.07–0.14다.

### 4.5 사후 분석 (사전 등록 아님, 2026-11-19)

출처: `results/exp165_privtree_resolution_selection/posthoc_analysis/`. 기준은 Privacy Holdout(Test 미사용), 5회 평균. PTMIX = EXP-164, PT32 = EXP-149, 모두 균등 복원.

**A. Spearman 개선은 어디서 왔나.** 수치 쌍마다 |ρ_Holdout − ρ_합성|을 구하고, 측정률이 PTMIX 대비 0.4 이상 오른 쌍을 "새로 측정됨"으로 묶었다.

| 데이터셋 | 쌍 수 | 새로 측정된 쌍 | 새로 측정된 쌍 오차 (PTMIX → PTRES) | 전체 개선 중 새로 측정된 쌍의 몫 | 나머지 쌍 오차 (PTMIX → PTRES) |
|---|---|---|---|---|---|
| Shoppers | 45 | 11 | 0.297 → 0.091 | 41% | 0.189 → 0.096 |
| Housing | 36 | 13 | 0.124 → 0.058 | 85% | 0.057 → 0.047 |
| Bank | 15 | 3 | 0.061 → 0.020 | 95% | 0.039 → 0.039 |
| MAGIC | 45 | 6 | 0.106 → 0.040 | 39% | 0.054 → 0.039 |
| Default | 91 | 9 | 0.127 → 0.071 | 22% | 0.095 → 0.072 |
| ACS | 6 | 2 | 0.037 → 0.020 | (전체 변화 +0.005, 구분 안 됨) | 0.029 → 0.039 |

새로 잰 쌍이 직접 좋아졌다. 원래 재던 쌍도 Shoppers·Default·MAGIC에서 함께 좋아졌다(모델 안에서 다른 쌍과 연결된 효과로 보이며, 확인하지 않았다).

**B. Default 예측 하락.** target이 들어간 측정 쌍이 줄었다. Default는 6.2 → 4.0, Shoppers 8.0 → 5.2, Bank 7.0 → 5.8이다. target 관계 보존율(MI 합 비율)은 Default에서 0.94 → 0.83으로 가장 많이 줄었다. 예산이 target 쌍에서 수치×수치 쌍으로 옮겨 간 것과 맞는다(Default 수치×수치 측정 23 → 42). Shoppers는 target 쌍이 줄었지만 보존율(0.83 → 0.82)과 XGB(0.567 → 0.634)는 유지되거나 좋아졌다.

**C. Housing 1-way 악화.** 악화는 세 열에 몰려 있다. 열별 1-way 오차(Wasserstein ÷ Holdout 표준편차)는 아래와 같다. 다른 6개 열은 0.02–0.27로 세 조건이 비슷하다.

| 열 | PT32 / PTMIX / PTRES |
|---|---|
| AveOccup | 2.2 / 10.4 / 20.4 |
| AveBedrms | 1.9 / 8.6 / 5.3 |
| AveRooms | 0.44 / 1.85 / 0.99 |

- AveOccup의 PrivTree 칸(rep2)은 32칸 중 16칸이 9.8 이상이다. 이 구간은 5,000–10,000 사이 7칸을 포함해 실제로는 거의 비어 있다(Holdout 99% 분위 5.4, 최댓값 83). 이 빈 칸들에 잡음 바닥만큼 질량이 남는다.
- 합성 데이터에서 Holdout 최댓값을 넘는 행의 비율은 다음과 같다. 최댓값은 7,300–10,000까지 나온다.
  - PTRES: 0.6–2.0%
  - PTMIX: 0.5–1.6%
  - PT32: 0–1.1%
- 해석(가설): 8칸 쌍 질의는 이 빈 칸들을 몇 개의 큰 칸으로 묶는다. 그래서 묶인 칸 안의 배분은 1-way 측정에만 의존한다. 그런데 PTRES는 1-way 재측정이 5.4 → 2.2라운드로 줄었다. 그 결과 잡음 낀 1-way가 빈 꼬리 칸에 준 질량이 남는다. 중앙값 복원에서도 같은 크기로 나빠서(rep2·3 wsd3 4.0 이상) 복원 방식 문제는 아니다. 이는 EXP-085의 "잡음 바닥 칸" 문제와 같은 종류다.

**D. 선택 해상도.** 측정된 수치×수치 쌍(5회 합)을 해상도별로 세었다.

| 데이터셋 | 8칸 | 16칸 | 32칸 |
|---|---:|---:|---:|
| Default | 143 | 65 | 3 |
| Housing | 134 | 16 | 0 |
| MAGIC | 108 | 33 | 0 |
| Shoppers | 73 | 3 | 0 |
| ACS | 22 | 9 | 0 |
| Bank | 12 | 1 | 0 |
| Adult | 10 | 1 | 0 |

16칸은 Default·MAGIC에서만 의미 있게 쓰였다.

## 5. 관찰 · 해석

### 관찰

- 사전 판정 R1(9:1:11). 사전 규칙에 따라 쌍 해상도는 AIM 선택에 맡기는 방법(PTRES)으로 고정한다.
- 해상도 후보 중 8칸이 대부분 골라졌다(데이터셋별 68–100%). 32칸은 Default에서 1%만 골라졌고 나머지 6개에서는 한 번도 골라지지 않았다. 라운드 후반에는 평균 해상도가 조금 올라갔다(Default 9.1 → 12.5, MAGIC 8.6 → 10.5).
- 같은 예산에서 수치×수치 측정 수가 크게 늘었다(Default 23.0 → 42.2, Housing 15.2 → 30.0, Shoppers 5.8 → 15.2). 서로 다른 쌍 수도 6개 데이터셋에서 늘었다(Adult만 같음).
- 가장 큰 이득은 Shoppers다. XGB 0.567 → 0.634, wsd3 0.279 → 0.165, Spearman 0.210 → 0.086으로 지금까지의 조건 중 가장 좋다. Spearman은 Default·Bank·MAGIC·Housing에서도 좋아졌다.
- wsd1은 ACS·Default·Bank·Shoppers 4개에서 좋아졌고(구간 0 미포함), 나빠진 데이터셋은 판정상 없다.
- 나빠진 칸은 Default XGB 하나다(0.507 → 0.491). PT32(0.474)보다는 높다.
- Housing 1-way 악화는 줄지 않았다. 1-way 재측정 라운드는 5.4 → 2.2로 줄었고(구간 0 미포함), wsd3 평균은 1.22 → 2.20, wsd1은 0.40 → 0.73이다. 반복 간 변동이 커서 판정상 구분되지 않지만 5회 중 2회(rep2·3)가 4 이상이다. 같은 실행에서 Housing RMSE와 Spearman은 지금까지 가장 좋다(0.679, 0.047).
- AMIX(EXP-161)보다 9:1 R1, PT16보다 13:2 R1, PT32보다 13:3 R2다.

### 해석 (가설)

- 선택 점수가 후보의 칸 수만큼 잡음 보정 항을 빼므로 칸이 적은 8칸 후보가 유리하다. 같은 쌍을 거칠게 재는 대신 더 많은 쌍을 재는 쪽으로 예산이 옮겨 간 것이 이득의 주된 경로로 보인다(측정 수 증가와 Spearman 개선이 같은 데이터셋에서 나타남). 개별 쌍 단위로 확인한 것은 아니다.
- 32칸 후보가 거의 쓰이지 않았으므로 실제로 작동한 것은 "8칸 또는 16칸" 선택이다. 해상도 선택이라기보다 더 싼 쌍 질의의 추가로 보는 편이 정확하다.
- Housing에서는 쌍 측정이 더 늘고 1-way 재측정이 더 줄었다. EXP-160·161·164에서 본 "쌍을 더 재면 1-way가 손해 본다"는 교환 관계가 더 강해진 것과 맞는다. 이번 변경은 이 문제를 겨냥했지만 해결하지 못했다.

## 6. 한계 · 이슈

- 같은 7개 개발 데이터셋에서 EXP-164 결과를 보고 설계했다. 이 실험 이후 방법을 고정하고 새 데이터셋에서 검증해야 한다.
- 후보 수가 늘면 지수 기전의 선택이 약간 더 흩어질 수 있다(비용은 같지만 최고 점수 후보를 고를 확률은 낮아진다).
- 해상도 후보(32·16·8)는 사전에 고정한 값이며 다른 조합은 시험하지 않는다.
- PTMIX·PT32·AMIX와는 독립 DP 잡음이다.
- Housing 1-way 악화는 그대로이며 오히려 평균이 커졌다(판정상 구분 안 됨, 반복 간 변동 큼). 사후 분석(4.5 C)으로 원인이 AveOccup·AveBedrms의 빈 꼬리 PrivTree 칸에 남은 잡음 질량으로 좁혀졌다. 후보 대책(미실행)은 두 가지다. 하나는 잡음 바닥 아래 1-way 칸을 0으로 두는 후처리로, 추가 DP 비용이 없다. 다른 하나는 PrivTree의 빈 구간 분할 제한이다.
- Default 예측 하락은 target 쌍 측정 감소(6.2 → 4.0)와 함께 나타났다. 인과는 확인하지 않았다.
- 32칸 후보는 거의 쓰이지 않아 "세밀한 해상도도 선택할 수 있다"는 효과는 확인되지 않았다.
- 결과표: 2026-11-18 사용자 요청으로 `결과표(new)/7개데이터셋_통합비교_최종.md`에 EXP164·EXP165 균등 복원 열을 추가했다(`results/table_update_20261118_exp164_165_final/`). `7개데이터셋_baseline3종_C0_전체생성량_비교.md`는 수정하지 않았다.

## 7. 다음 단계 (TODO)

- [x] 등록, 감독·요약 자체 검사
- [x] 기전 공개 검사(동일성·후보 구조·민감도), 공개 생성 검사 7개, 동결, 승인 기록
- [x] private 실행 35개 + 평가 70개, 사전 판정 요약
- [x] 문서·README 갱신
- [ ] 방법 고정(PTRES) 후 새 데이터셋·ε 곡선 검증
- [ ] Housing 1-way 악화 원인 분리(방법 고정 이후 별도 실험)
- [ ] PPSyn 직접 비교(EXP-166): 사전 규칙상 판정이 "effective"이므로 OURS 조건은 PTRES. private 실행은 사용자 승인 대기

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| 코드 | `scripts/exp165_{common,mechanism,entry,setup,supervise,tests,summary}.py` (구간화·복원·평가 `exp149_*`, 생성 단계 `exp164_entry` 무수정) |
| 결과 위치 | `results/exp165_privtree_resolution_selection/` |
| 환경 | 구간화 `.runtime/envs/dpmm`, 생성 `.runtime/envs/aim`, 평가 `.runtime/envs/privpgd`, CPU 36–63, 작업자 7 × 4코어 (GPU 미사용) |
| seed | 최종 추출·복원 공개 seed 1650000 + rep, DP 잡음은 OS 엔트로피(저장 안 함) |
| privacy 설정 | ε = 1, δ = 1e-6, 행 단위 add/remove, PrivTree ρ의 10%, 늦은 단계 예비 5%. MIA는 평가기 기본 설정 |
