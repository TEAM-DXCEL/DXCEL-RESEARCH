# EXP-006 · fraud_detection — 조건부 구조 손상과 TSTR 미탐 증가의 셀 단위 연관

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-25 ~ 2026-09-25 |
| **상태** | ✅ 완료 |
| **데이터셋** | EXP-002 분할 그대로 — Real Train 1,167,007 · Synthetic 1,167,007 · External Real Test 555,719 (fraud 2,145) |
| **생성 모델** | 새로 학습하지 않음 — EXP-002의 TabDiff 합성 데이터를 재사용 |
| **평가 모델** | XGBoost TRTR / TSTR (EXP-002와 같은 설정으로 재학습, 행 단위 예측 저장) |
| **평가 축** | Fidelity × Utility 연결 |
| **한 줄 결론** | 사전 고정 기준은 경계선에서 충족했다 (ρ(LiftLoss, ΔFNR) = 0.461, 단측 p = 0.049). 사후 분석 3개를 종합하면: TSTR의 **전체** FNR 증가는 대부분 운영점 차이였다 (같은 FPR에서 전체 FNR 0.347 vs TRTR 0.343). 그러나 **같은 FPR에서도 놓치는 fraud가 LiftLoss 큰 셀로 옮겨 가는 셀별 신호가 남는다** (ρ = 0.726, 단측 p = 0.002). 이 차이는 순위(AUC)보다 운영점 근처의 확률 차이에서 나타난다. 모두 사후 분석이며 인과가 아니다 |

---

## 1. 왜 했나

EXP-003 ~ 005는 Synthetic의 `Fraud × Category × Amount` 구조가 Real과 다르다는 것을 보였다. 그러나 이 차이가 **downstream 모델 행동과 관련이 있는지**는 확인하지 않았다. EXP-002에서는 TSTR Recall이 0.6573 → 0.5851로 떨어졌지만, 이것이 조건부 구조 손상과 관련 있는지는 몰랐다.

> 질문: Real에서는 위험했던 (category × 금액 구간) 셀을 Synthetic이 덜 위험하게 표현했다면, Synthetic으로 학습한 모델(TSTR)은 그 셀의 실제 fraud를 TRTR보다 더 많이 놓치는가?

인과를 확인하는 실험이 아니다. **셀 단위 연관**만 본다.

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| EXP-002 Utility는 전체 지표만 있음 | External Test를 EXP-003과 같은 셀로 나눠 셀마다 TRTR vs TSTR 비교 |
| TRTR/TSTR의 행 단위 예측이 저장되지 않음 | 같은 설정으로 재학습하고 예측을 저장. EXP-002 전체 지표가 그대로 나오는지 먼저 확인 |
| External Test는 시간상 뒤쪽이라 TRTR도 성능이 변함 (temporal shift) | 절대 성능 대신 **같은 행에 대한 TSTR − TRTR 차이**를 본다 |

---

## 2. 설정 한눈에 보기 (사전 고정 — External Test를 셀별로 집계하기 전에 확정)

### 2.1 데이터와 모델

| 역할 | 파일 | 비고 |
|---|---|---|
| TRTR 학습 | `data/processed/fraud_detection/real_train.csv` (1,167,007) | EXP-002와 동일 |
| TSTR 학습 | `data/synthetic/fraud_detection/tabdiff_final_1167007.csv` (1,167,007) | EXP-002와 동일 |
| 평가 | `data/processed/fraud_detection/real_test.csv` (555,719, fraud 2,145) | 학습 · 선택에 쓰지 않음 |
| Fidelity 값 | EXP-003 `results/fidelity/fraud_detection/amount_fraud_structure_category/` | 새로 계산하지 않음 |

- 분류기: XGBoost, EXP-002와 같은 하이퍼파라미터 · seed 42 · threshold 0.5 · CPU (`README.md` 3.2)
- 재학습 스크립트: `train_real_baseline_fraud_detection.py`, `train_synthetic_tstr_fraud_detection.py`에 `--save-predictions` 옵션만 추가 (학습 로직은 그대로)
- **재현 확인 (진행 조건)**: 재학습한 두 모델의 전체 지표 CSV가 EXP-002 결과와 같아야 다음 단계로 간다.

### 2.2 셀

- 셀 = EXP-003의 `category × global Real Amount 구간` (구간 B01–B05, 경계는 `real_amount_bin_definitions.csv`의 Real 분위수 0.5 / 0.75 / 0.9 / 0.95)
- External Test 행에도 **같은 Real 경계**를 적용한다. Real 범위 밖(UNDERFLOW/OVERFLOW) Test 행은 분석에서 빼고 개수만 기록한다.
- **Eligible 셀**: External Test fraud n ≥ 30 **그리고** EXP-003 `cell_status == ok`

### 2.3 변수

| 구분 | 이름 | 정의 | 출처 |
|---|---|---|---|
| Fidelity (primary) | **LiftLoss** | Lift_Real − Lift_Syn (Real 학습분과 Synthetic의 셀 fraud rate ÷ 전체 fraud rate). 양수 = Synthetic이 위험을 **과소** 표현 | EXP-003 `z_bin_fraud_rates_global.csv` |
| Fidelity (secondary 2) | ShareLoss | P_Real(셀 \| fraud) − P_Syn(셀 \| fraud). 양수 = Synthetic 학습 데이터에서 이 셀의 fraud를 덜 보여줌 | EXP-003 `z_bin_class_shares_global.csv` |
| Utility (primary) | **ΔFNR** | FNR_TSTR − FNR_TRTR (셀의 Test fraud 행 중 예측 0의 비율, threshold 0.5). 양수 = TSTR이 더 많이 놓침 | 재학습 예측 |

### 2.4 분석

| 구분 | 내용 |
|---|---|
| **Primary** | Spearman ρ(LiftLoss, ΔFNR), eligible 셀. **사전 예상 방향: ρ > 0** |
| 유의성 | cell-label permutation 10,000회 (ΔFNR을 셀 사이에서 섞음). **primary p는 단측 (ρ > 0)**, 양측 p도 같이 저장 |
| 불확실성 | **paired bootstrap** 10,000회: 셀마다 Test fraud 행을 복원추출하고, 뽑힌 행의 TRTR 예측과 TSTR 예측을 **쌍으로** 가져가 ΔFNR 재계산 → ρ 재계산 → percentile 95% CI. Fidelity 값(EXP-003)은 고정 (불확실성을 전파하지 않음) |
| Secondary 1 | Spearman ρ(\|LiftLoss\|, \|ΔFNR\|) — 방향과 관계없이 "크게 다르면 크게 다른가" |
| Secondary 2 | Spearman ρ(ShareLoss, ΔFNR) — 사전 예상 방향 ρ > 0 |
| 셀별 기록 | 셀마다 Test fraud n, FNR_TRTR, FNR_TSTR, ΔFNR (paired bootstrap CI), LiftLoss, ShareLoss |
| 보조 기록 | 셀별 FPR_TRTR / FPR_TSTR (Test 정상 행). 연관 분석에는 쓰지 않음 |
| seed | 42 |

### 2.5 해석 규칙 (사전 고정)

- primary 단측 permutation p < 0.05이고 bootstrap CI 하한 > 0 → "LiftLoss가 큰 셀일수록 TSTR의 미탐 증가가 크다"는 **연관**을 보고한다. 인과로 쓰지 않는다.
- 그렇지 않으면 "이 설정에서 셀 단위 연관은 확인되지 않았다"고 보고한다. eligible 셀이 적어(§6) **연관이 없다는 증거로 쓰지 않는다**.
- secondary 결과는 primary와 같은 방향일 때 보조 근거로만 쓴다.

### 2.6 사후 robustness 분석: threshold 없는 점수 지표 (2026-09-25 추가)

> **post-hoc robustness analysis.** 본 분석(§2.4)의 결과를 본 뒤 추가했다. 14셀 중 5셀에서 TRTR · TSTR 모두 FNR = 1이라 ΔFNR이 포화됐기 때문이다. 이 분석은 §2.4 primary 결론을 바꾸지 않고 해석의 강도만 조정한다. 셀별 점수 값을 보기 전에 아래 정의를 고정했다.

| 항목 | 내용 |
|---|---|
| 셀 | §2.2와 같은 eligible 14셀 (기준 변경 없음) |
| Fidelity | LiftLoss (§2.3과 동일) |
| **Utility (robustness primary)** | **ΔAUC_c = AUC_c(TRTR) − AUC_c(TSTR)**. AUC_c = 셀 c의 Test fraud 행 vs **External Test 정상 행 전체**의 Mann–Whitney AUC (fraud 점수 > 정상 점수면 1, 같으면 0.5). 두 모델 모두 같은 정상 pool 사용. 양수 = TSTR이 그 셀의 fraud를 정상 거래보다 덜 위로 올림 |
| Utility (secondary) | Δp_c = mean(p_TRTR) − mean(p_TSTR) (셀 c의 Test fraud 행). 확률 척도(calibration · prior) 차이의 영향을 AUC와 비교하는 용도 |
| 연관 | Spearman ρ(LiftLoss, ΔAUC), 예상 방향 + |
| 유의성 | cell-label permutation 10,000회, 단측 (+) · 양측 |
| 불확실성 | paired bootstrap 10,000회: 셀마다 fraud 행을 복원추출하고 각 행의 TRTR · TSTR 점수를 쌍으로 가져감. 정상 pool은 고정 (55만 행이라 변동이 작고, fraud 쪽 불확실성이 핵심) |
| 해석 | 같은 방향 · 유의 → "FNR 포화를 없애도 같은 방향의 관계가 유지됨". 관계가 사라짐 → "ΔFNR 연관은 threshold · 포화에 민감했을 가능성". 더 강해져도 "threshold 없는 순위 지표에서도 일관된 방향이 관찰됨"까지만 쓴다 (인과 아님) |
| 주의 | 셀 AUC는 "그 셀의 fraud vs **전체** 정상"이다. 셀 안에서 fraud와 정상을 가르는 능력과는 다르다. 목적(실제 탐지 모델이 그 fraud를 전체 정상 중 얼마나 위로 올리는가)에 맞춰 이 정의를 택했다 |

### 2.7 사후 robustness #3 (마지막): 같은 FPR 운영점 (2026-09-25 추가)

> **post-hoc robustness analysis.** EXP-006의 결과를 본 뒤 추가했다. **External Test 정상 행의 일부를 운영점 calibration에 사용하므로, 독립적인 최종 성능 평가로 해석하지 않는다.** 결과와 관계없이 이 분석을 마지막으로 EXP-006을 닫는다.

- 질문: TSTR의 FNR 증가는 전역적인 운영점 차이(threshold 0.5에서 TRTR FPR 0.044% vs TSTR 0.019%) 때문인가, 같은 FPR에서도 셀별로 남는가?

| 항목 | 내용 |
|---|---|
| Calibration / evaluation 분리 | External Test의 **정상 행만** 고정 seed(`SeedSequence([42, 7])`)로 50:50 분할. fraud 행은 threshold 결정에 쓰지 않는다 |
| 목표 운영점 | calibration 정상 행에서 TRTR(threshold 0.5)의 오탐 건수 k |
| TSTR threshold t* | calibration 정상 행에서 TSTR 오탐이 **k건 이하**가 되는 가장 낮은 threshold (확률 ≥ t*이면 fraud). 한 번 정하면 고정 |
| TRTR | threshold 0.5 그대로 |
| 셀 · Fidelity | 같은 14셀, LiftLoss |
| **Utility** | ΔFNR_matched = FNR_TSTR(t*) − FNR_TRTR(0.5), External Test **fraud 행 전부** |
| 연관 | Spearman ρ(LiftLoss, ΔFNR_matched), 예상 방향 + |
| 유의성 · 불확실성 | 기존과 같음: cell-label permutation 10,000회, paired bootstrap 10,000회 |
| 확인용 보고 | evaluation 정상 행에서 두 모델의 실제 FPR (운영점이 실제로 맞았는지) |
| 해석하지 않는 출력 | 스크립트가 함께 내는 secondary 두 개(\|LiftLoss\|, ShareLoss)는 저장만 하고 해석하지 않는다 |
| 해석 | 관계가 크게 약해지거나 사라짐 → "기존 FNR 증가는 상당 부분 TSTR의 전역 운영점 차이로 설명될 가능성". 비슷한 관계가 남음 → "전역 threshold 차이만으로 설명되지 않는 셀별 저하 신호가 남음" |

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-25 | 설계 사전 고정 (이 문서 §2). 이 시점까지 External Test를 셀별로 집계하지 않았다 | — | — | ✅ |
| 2026-09-25 | 학습 스크립트에 `--save-predictions` 추가 (학습 로직 변경 없음) | `train_real_baseline_fraud_detection.py`, `train_synthetic_tstr_fraud_detection.py` | — | ✅ |
| 2026-09-25 | TRTR / TSTR 재학습 + 행 단위 예측 저장. **재현 확인**: 지표 · confusion CSV 5개가 EXP-002 결과와 byte 단위로 동일 (FN 735 / 890) | 위 두 스크립트 `--save-predictions --n-jobs 1` | `results/utility/fraud_detection/exp006_rerun/` | ✅ |
| 2026-09-25 | 분석 스크립트 작성 · 검증 (행 단위 Spearman = scipy, multinomial paired bootstrap = 행 단위 paired 재추출과 같은 분포: 평균 · 표준편차 일치) | `evaluate_fidelity_utility_linkage.py` | — | ✅ |
| 2026-09-25 | 본 분석 (사전 고정) | `evaluate_fidelity_utility_linkage.py` | `results/linkage/fraud_detection/lift_loss_vs_fnr/` | ✅ |
| 2026-09-25 | **사후 민감도**: TRTR · TSTR이 모두 FNR = 1인 셀 제외. 결과를 본 뒤 추가함 (`--exclude-both-fnr-one` 옵션도 이때 추가). 이 옵션을 넣기 전에 만든 본 분석의 `cells_all.csv`에는 `both_fnr_one` 컬럼이 없다 | 〃 `--exclude-both-fnr-one` | `results/linkage/fraud_detection/lift_loss_vs_fnr/posthoc_exclude_both_fnr_one/` | ✅ |
| 2026-09-25 | **사후 robustness** (§2.6): threshold 없는 셀 AUC · 평균 확률. 정의를 먼저 고정한 뒤 계산. 스크립트에 `--utility score` 추가 (기본 ΔFNR 모드는 결과가 그대로 재현됨: `linkage_results.csv` byte 동일). 행 단위 Mann–Whitney 평균 = sklearn `roc_auc_score` 확인 (tie 포함) | `evaluate_fidelity_utility_linkage.py --utility score` | `results/linkage/fraud_detection/lift_loss_vs_fnr/posthoc_threshold_free_auc/` | ✅ |
| 2026-09-25 | **사후 robustness #3 (마지막)** (§2.7): 같은 FPR 운영점. 정의를 먼저 고정한 뒤 계산. `--tstr-fpr-matched` 추가 (기본 모드 결과는 그대로 재현됨). threshold 규칙은 동점이 있는 예제로 확인 | `evaluate_fidelity_utility_linkage.py --tstr-fpr-matched` | `results/linkage/fraud_detection/lift_loss_vs_fnr/posthoc_fpr_matched/` | ✅ |

---

## 4. 결과

> 출처: `results/linkage/fraud_detection/lift_loss_vs_fnr/` (`linkage_results.csv`, `cells_all.csv`, `README.md`). 사후 민감도는 `results/linkage/fraud_detection/lift_loss_vs_fnr/posthoc_exclude_both_fnr_one/`.

### 4.1 Coverage

| 항목 | 값 |
|---|---:|
| External Test fraud | 2,145 |
| Real 금액 범위 밖 Test 행 | 0 |
| Eligible 셀 (Test fraud ≥ 30 · EXP-003 ok) / 전체 | 14 / 70 |
| Eligible 셀에 들어간 Test fraud | 2,089 (97.4%) |
| 전체 FNR TRTR → TSTR | 0.343 → 0.415 |

### 4.2 연관 (사전 고정 분석, 14셀)

| 분석 | Spearman ρ | 단측 p (예상 +) | 양측 p | paired bootstrap 95% CI |
|---|---:|---:|---:|---|
| **Primary: LiftLoss ↔ ΔFNR** | **0.461** | **0.049** | 0.099 | [0.323, 0.672] |
| Secondary 1: \|LiftLoss\| ↔ \|ΔFNR\| | 0.569 | 0.018 | 0.038 | [0.438, 0.718] |
| Secondary 2: ShareLoss ↔ ΔFNR | 0.497 | 0.037 | 0.074 | [0.375, 0.672] |

permutation 10,000회, bootstrap 10,000회.

### 4.3 사후 민감도: 두 모델 모두 FNR = 1인 5개 셀 제외 (9셀)

| 분석 | Spearman ρ | 단측 p | 양측 p | bootstrap 95% CI |
|---|---:|---:|---:|---|
| Primary | 0.400 | 0.137 | 0.282 | [0.167, 0.617] |
| Secondary 1 | 0.133 | 0.365 | 0.746 | [−0.150, 0.410] |
| Secondary 2 | 0.300 | 0.220 | 0.432 | [0.117, 0.500] |

제외된 셀: `food_dining` B03, `kids_pets` · `travel` · `personal_care` · `health_fitness` B01.

### 4.4 Eligible 셀 (LiftLoss 큰 순)

| category | 구간 | Test fraud | Lift Real → Syn | LiftLoss | FNR TRTR → TSTR | ΔFNR [95% CI] |
|---|---|---:|---|---:|---|---|
| misc_net | B05 (>$196) | 267 | 23.4 → 14.0 | 9.35 | 0.217 → 0.375 | +0.157 [0.112, 0.202] |
| shopping_net | B05 | 506 | 30.9 → 23.3 | 7.62 | 0.202 → 0.273 | +0.071 [0.047, 0.095] |
| home | B05 | 65 | 12.9 → 5.9 | 7.00 | 0.800 → 1.000 | +0.200 [0.108, 0.292] |
| grocery_pos | B05 | 485 | 22.5 → 17.2 | 5.36 | 0.023 → 0.041 | +0.019 [0.002, 0.035] |
| food_dining | B03 ($83–137) | 44 | 2.16 → 1.32 | 0.84 | 1.000 → 1.000 | 0 |
| gas_transport | B01 (≤$47) | 154 | 5.43 → 4.72 | 0.71 | 0.033 → 0.396 | **+0.364** [0.286, 0.442] |
| kids_pets | B01 | 65 | 0.71 → 0.48 | 0.23 | 1.000 → 1.000 | 0 |
| travel | B01 | 40 | 0.60 → 0.39 | 0.21 | 1.000 → 1.000 | 0 |
| personal_care | B01 | 59 | 0.58 → 0.47 | 0.11 | 1.000 → 1.000 | 0 |
| health_fitness | B01 | 52 | 0.52 → 0.44 | 0.09 | 1.000 → 1.000 | 0 |
| grocery_net | B01 | 41 | 1.22 → 1.25 | −0.03 | 1.000 → 0.976 | −0.024 [−0.073, 0] |
| misc_pos | B01 | 39 | 0.43 → 1.03 | −0.60 | 1.000 → 0.872 | −0.128 [−0.231, −0.026] |
| entertainment | B05 | 59 | 9.63 → 11.32 | −1.69 | 0.610 → 0.695 | +0.085 [−0.051, 0.220] |
| shopping_pos | B05 | 213 | 15.2 → 18.8 | −3.57 | 0.362 → 0.413 | +0.052 [0.014, 0.094] |

### 4.5 사후 robustness: threshold 없는 점수 지표 (§2.6, 14셀)

> 출처: `results/linkage/fraud_detection/lift_loss_vs_fnr/posthoc_threshold_free_auc/` (`linkage_results.csv`, `cells_all.csv`)

| 분석 | Spearman ρ | 단측 p (예상 +) | 양측 p | paired bootstrap 95% CI |
|---|---:|---:|---:|---|
| **Robustness primary: LiftLoss ↔ ΔAUC** | **−0.099** | 0.627 | 0.747 | [−0.222, 0.002] |
| Secondary: LiftLoss ↔ Δ평균 확률 | **0.701** | **0.004** | 0.008 | [0.622, 0.793] |

| category | 구간 | LiftLoss | AUC TRTR → TSTR | ΔAUC | 평균 확률 TRTR → TSTR | Δp |
|---|---|---:|---|---:|---|---:|
| misc_net | B05 | 9.35 | 0.9996 → 0.9996 | 0.0000 | 0.730 → 0.674 | +0.056 |
| shopping_net | B05 | 7.62 | 0.9996 → 0.9998 | −0.0002 | 0.729 → 0.679 | +0.051 |
| home | B05 | 7.00 | 0.9893 → 0.9873 | +0.0019 | 0.246 → 0.091 | +0.155 |
| grocery_pos | B05 | 5.36 | 0.9997 → 0.9999 | −0.0002 | 0.945 → 0.847 | +0.098 |
| food_dining | B03 | 0.84 | 0.9667 → 0.8851 | +0.0816 | 0.020 → 0.013 | +0.007 |
| gas_transport | B01 | 0.71 | 0.9999 → 0.9987 | +0.0013 | 0.809 → 0.456 | +0.353 |
| kids_pets | B01 | 0.23 | 0.9761 → 0.9003 | +0.0759 | 0.034 → 0.013 | +0.021 |
| travel | B01 | 0.21 | 0.9314 → 0.8238 | +0.1076 | 0.010 → 0.013 | −0.002 |
| personal_care | B01 | 0.11 | 0.9849 → 0.9114 | +0.0735 | 0.039 → 0.012 | +0.027 |
| health_fitness | B01 | 0.09 | 0.9654 → 0.9011 | +0.0643 | 0.024 → 0.012 | +0.012 |
| grocery_net | B01 | −0.03 | 0.9982 → 0.9932 | +0.0050 | 0.211 → 0.157 | +0.054 |
| misc_pos | B01 | −0.60 | 0.9735 → 0.9368 | +0.0367 | 0.030 → 0.124 | −0.094 |
| entertainment | B05 | −1.69 | 0.9992 → 0.9992 | +0.0001 | 0.423 → 0.465 | −0.042 |
| shopping_pos | B05 | −3.57 | 0.9990 → 0.9996 | −0.0007 | 0.612 → 0.630 | −0.018 |

### 4.6 사후 robustness #3: 같은 FPR 운영점 (§2.7, 14셀)

> 출처: `results/linkage/fraud_detection/lift_loss_vs_fnr/posthoc_fpr_matched/` (`linkage_results.csv`, `cells_all.csv`, `run_metadata.json`). External Test 정상 행의 절반을 운영점 calibration에 사용했으므로 최종 성능 평가로 해석하지 않는다.

**운영점 맞추기**

| 항목 | 값 |
|---|---:|
| calibration / evaluation 정상 행 | 276,787 / 276,787 |
| calibration 오탐: TRTR (0.5) / TSTR (t*) | 136 / 136 |
| TSTR threshold t* | 0.4205 |
| **evaluation FPR: TRTR / TSTR** | **0.0383% / 0.0401%** |
| 전체 Test fraud FNR: TRTR (0.5) / TSTR (0.5) / **TSTR (t*)** | 0.343 / 0.415 / **0.347** |

**연관**

| 분석 | Spearman ρ | 단측 p | 양측 p | paired bootstrap 95% CI |
|---|---:|---:|---:|---|
| **LiftLoss ↔ ΔFNR_matched** | **0.726** | **0.002** | 0.003 | [0.452, 0.744] |

(스크립트가 함께 낸 secondary 두 개는 §2.7에 따라 해석하지 않는다: `linkage_results.csv`에 저장됨)

| category | 구간 | LiftLoss | FNR TRTR (0.5) | FNR TSTR (0.5 → t*) | ΔFNR_matched [95% CI] |
|---|---|---:|---:|---|---|
| misc_net | B05 | 9.35 | 0.217 | 0.375 → 0.285 | +0.067 [0.019, 0.116] |
| shopping_net | B05 | 7.62 | 0.202 | 0.273 → 0.158 | −0.044 [−0.073, −0.014] |
| home | B05 | 7.00 | 0.800 | 1.000 → 1.000 | +0.200 [0.108, 0.308] |
| grocery_pos | B05 | 5.36 | 0.023 | 0.041 → 0.029 | +0.006 [−0.008, 0.021] |
| food_dining | B03 | 0.84 | 1.000 | 1.000 → 1.000 | 0 |
| gas_transport | B01 | 0.71 | 0.033 | 0.396 → 0.331 | +0.299 [0.227, 0.370] |
| kids_pets | B01 | 0.23 | 1.000 | 1.000 → 1.000 | 0 |
| travel | B01 | 0.21 | 1.000 | 1.000 → 1.000 | 0 |
| personal_care | B01 | 0.11 | 1.000 | 1.000 → 1.000 | 0 |
| health_fitness | B01 | 0.09 | 1.000 | 1.000 → 1.000 | 0 |
| grocery_net | B01 | −0.03 | 1.000 | 0.976 → 0.902 | −0.098 [−0.195, −0.024] |
| misc_pos | B01 | −0.60 | 1.000 | 0.872 → 0.821 | −0.179 [−0.308, −0.077] |
| entertainment | B05 | −1.69 | 0.610 | 0.695 → 0.525 | −0.085 [−0.220, 0.051] |
| shopping_pos | B05 | −3.57 | 0.362 | 0.413 → 0.263 | −0.099 [−0.146, −0.056] |

---

## 5. 관찰 · 해석

**관찰** (수치로 확인된 것)
1. **사전 고정 기준은 충족했다** (단측 p = 0.049 < 0.05, CI 하한 0.32 > 0). 하지만 p가 기준선 바로 아래이고, 양측 p는 0.099다.
2. **LiftLoss가 가장 큰 4개 셀(모두 >$196 고액 구간)은 모두 ΔFNR > 0이고, CI도 0을 넘는다** (+0.019 ~ +0.200). Real에서 가장 위험했던 고액 셀을 Synthetic이 덜 위험하게 표현한 곳에서 TSTR이 더 많이 놓쳤다.
3. **Synthetic이 위험을 과대 표현한 `misc_pos` B01(LiftLoss −0.60)에서는 TSTR이 오히려 덜 놓쳤다** (ΔFNR −0.128). 예상 방향과 맞는다.
4. **예상과 다른 셀도 있다.** `gas_transport` B01은 LiftLoss가 작은데(0.71) ΔFNR이 가장 크다 (+0.364). `shopping_pos` B05는 LiftLoss가 음수인데(−3.57) ΔFNR이 양수다 (+0.052).
5. **14셀 중 5셀은 두 모델 모두 fraud를 전부 놓친다** (FNR = 1, 모두 저액 구간). 이 셀들의 ΔFNR은 0에 묶여 정보가 없다. 이 셀들을 빼면 primary ρ = 0.40, p = 0.14 (§4.3, 사후).
6. **(사후 robustness) 셀 AUC로 보면 LiftLoss와 연관이 없다** (ρ = −0.10). 고액 셀 4개(LiftLoss 상위)는 TRTR · TSTR 모두 AUC ≈ 0.99–1.00이라 AUC가 거의 변하지 않는다. AUC 하락은 오히려 **저액 셀**(`food_dining`, `kids_pets`, `travel`, `personal_care`, `health_fitness`: +0.06 ~ +0.11)에서 크다.
7. **(사후 robustness) 평균 확률 하락과는 강하게 연관된다** (ρ = 0.70, p = 0.004). LiftLoss 상위 고액 셀에서 TSTR은 실제 fraud에 확률을 0.05–0.16 낮게 준다. 반대로 Synthetic이 위험을 과대 표현한 셀(`misc_pos` B01, `entertainment` · `shopping_pos` B05)에서는 TSTR 확률이 더 높다.
8. **(사후 #3) 전체 FNR 차이는 대부분 운영점 때문이었다.** TSTR을 TRTR과 같은 FPR로 맞추면 전체 FNR이 0.415 → 0.347로 TRTR(0.343)과 거의 같아진다.
9. **(사후 #3) 그러나 셀별 연관은 남고 더 뚜렷하다** (ρ = 0.726, p = 0.002). 같은 오탐 예산에서 TSTR은 LiftLoss가 큰 셀(`misc_net`, `home`, `gas_transport`)에서 더 놓치고, LiftLoss가 음수인 셀(`shopping_pos`, `misc_pos`, `grocery_net`)에서 덜 놓친다. 예외로 `shopping_net` B05는 LiftLoss가 크지만 같은 FPR에서 오히려 덜 놓친다 (−0.044).

**해석** (추정 — 단정하지 않음)
- **"약하고 불안정한 양의 연관"**이 가장 정확한 요약이다. 방향은 가설과 맞지만 (관찰 2 · 3), 연관의 유의성은 FNR = 1로 포화된 셀에 크게 의존한다 (관찰 5).
- 가장 설득력 있는 부분은 **고액 구간 4개 셀**이다. Real에서 lift가 가장 높았던 셀들에서 Synthetic lift가 낮아졌고, 그 셀들에서 TSTR의 미탐이 일관되게 늘었다. 이 4개 셀이 Test fraud의 62% (1,323 / 2,145)를 차지한다.
- `gas_transport` B01의 큰 ΔFNR은 lift 차이로 설명되지 않는다. EXP-005에서 `gas_transport` fraud도 혼합으로 설명되지 않는 잔차가 있었다 (최대 CDF 차이 0.099). lift 이외의 다른 구조 차이(예: 셀 안의 금액 분포, 다른 feature)가 관련 있을 수 있다. 확인하지 않았다.
- bootstrap CI가 좁은 이유는 **셀 안의 행만** 재추출하기 때문이다. "어떤 셀이 분석에 들어갔는가"의 불확실성은 CI에 없다. permutation p와 사후 민감도가 더 보수적인 판단 근거다.
- **사후 robustness 결과로 보면 (§4.5), 위 연관은 "순위가 나빠졌다"가 아니라 "확률이 낮아졌다"는 쪽이다.** LiftLoss가 큰 고액 셀에서 TSTR은 실제 fraud를 여전히 거의 모든 정상 거래보다 위에 두지만(AUC ≈ 1), 확률은 낮게 준다. 그래서 threshold 0.5에서 놓치는 fraud가 늘어난다. 즉 이 셀들에서의 영향은 **고정 threshold를 쓰는 운영 방식에서 나타나고, 순위 기반(top-k) 운영에서는 거의 나타나지 않을 수 있다.**
- 이 확률 하락이 단순한 전체 확률 척도(prior) 차이 때문일 가능성은 낮아 보인다. Synthetic은 fraud 비율이 더 높아서(×1.72), prior 효과라면 TSTR 확률이 전체적으로 **올라가야** 한다. 실제로 Synthetic이 위험을 과대 표현한 셀에서는 TSTR 확률이 더 높았다. 다만 모델 calibration을 직접 분석하지는 않았다.
- **셀 AUC 지표에도 포화가 있었다.** FNR은 저액 셀에서, "셀 fraud vs 전체 정상" AUC는 고액 셀에서 천장에 붙는다. 사전에 이 지표를 고를 때 예상하지 못했다. 따라서 ΔAUC의 무연관은 "순위 손상이 없다"는 증거라기보다 "이 지표로는 고액 셀의 차이를 볼 수 없다"는 뜻에 가깝다.
- **사후 #3의 결과는 §2.7에서 정한 두 번째 경우**("전역 threshold 차이만으로 설명되지 않는 셀별 저하 신호가 남음")에 해당한다. TSTR의 전체 성능 손실은 대부분 더 엄격한 운영점 때문이지만, 같은 오탐 예산 안에서 **어느 fraud를 놓치는지**는 LiftLoss와 함께 움직였다. Synthetic에서 위험이 과소 표현된 셀의 fraud를 더 놓치고, 과대 표현된 셀의 fraud를 더 잡는 방향이다.
- 사후 분석 세 개(포화 셀 제외, 셀 AUC, 같은 FPR)를 모두 보고한다. 결과를 본 뒤 추가한 분석이 여럿이므로, 이 결론은 다른 seed · 모델 · 데이터셋에서의 재현이 필요한 **가설 수준**으로 둔다.
- 종합: **Fidelity 손실(LiftLoss)은 TSTR 모델이 해당 셀의 실제 fraud에 주는 확신(확률)의 하락과 일관되게 함께 나타났다.** 이는 사후 분석이며 인과가 아니다.
- 인과는 확인하지 않았다. 다음 단계인 oracle repair(구성비 reweighting 후 재학습)가 이를 직접 시험할 수 있다. 특히 고액 4개 셀에서 FNR이 회복되는지가 핵심이다.

---

## 6. 한계 · 이슈

- **셀 수가 적다**: Real fraud가 소수의 셀에 몰려 있어 (EXP-003: 98셀 중 19셀에만 Real fraud) eligible 셀은 많아야 십여 개로 예상된다. 검정력이 낮다.
- **생태학적 연관**: 셀 단위 상관이다. 셀 안의 개별 거래에 대해 말하지 않는다.
- LiftLoss는 EXP-003의 점추정값이다. 그 불확실성은 CI에 반영되지 않는다.
- threshold 0.5 고정 FNR만 본다. 다른 threshold나 확률 순위 기반 지표는 보지 않는다.
- **FNR 포화 (결과를 보고 확인)**: 저액 구간에서는 TRTR도 fraud를 거의 전부 놓친다. 이런 셀은 ΔFNR이 0에 묶여 연관 분석에 정보를 주지 못하지만, eligibility 규칙에서 미리 빼지 않았다. 다음 연관 분석에서는 사전 고정 단계에서 처리 방법을 정한다.
- EXP-003 ~ 005와 같은 한계: Sparkov 시뮬레이션 1개, TabDiff 1회 학습.

---

## 7. 다음 단계 (TODO)

- [ ] Oracle repair (EXP-008 후보): Synthetic을 `Fraud × Category × Amount 구간` 구성비에 맞게 reweighting해 TSTR 재학습. 고액 4개 셀의 FNR 회복 여부를 primary로 사전 고정
- [x] 상태를 ✅로 바꾸고 `experiments/README.md`에 추가 (2026-09-25, 사후 #3을 마지막으로 종료)
- [ ] EXP-007: class별 XGB-C2ST + wNMIS

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | XGBoost 42 (EXP-002와 동일) · permutation / bootstrap 42 |
| 결과 위치 | 재학습 `results/utility/fraud_detection/exp006_rerun/{trtr,tstr}/` (예측 `test_predictions.csv`), 연관 분석 `results/linkage/fraud_detection/lift_loss_vs_fnr/`, 사후 분석 `…/posthoc_exclude_both_fnr_one/` · `…/posthoc_threshold_free_auc/` (`--utility score`) · `…/posthoc_fpr_matched/` (`--tstr-fpr-matched`) |
| 실행 명령 | 재학습: `python scripts/train_real_baseline_fraud_detection.py --output-dir results/utility/fraud_detection/exp006_rerun/trtr --n-jobs 1 --save-predictions` (TSTR도 같은 방식). 분석: `python scripts/evaluate_fidelity_utility_linkage.py --test-path data/processed/fraud_detection/real_test.csv --trtr-predictions …/trtr/test_predictions.csv --tstr-predictions …/tstr/test_predictions.csv --fidelity-dir results/fidelity/fraud_detection/amount_fraud_structure_category --output-dir results/linkage/fraud_detection/lift_loss_vs_fnr --min-test-fraud 30 --n-permutations 10000 --n-bootstrap 10000 --seed 42` (CPU만 사용) |
| 환경 | conda env `tabdiff` · Python 3.10.19 · pandas 2.3.3 · numpy 1.26.4 · scipy 1.15.3 · xgboost 3.2.0 |
