# EXP-003 · fraud_detection — Amount–Fraud–Category 조건부 구조 보존

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-25 ~ 2026-09-25 |
| **상태** | ✅ 완료 |
| **데이터셋** | EXP-002와 동일 — Sparkov `fraudTrain`의 TabDiff 실제 학습분 1,050,306 rows (fraud 0.581%) vs Synthetic 1,167,007 rows (fraud 0.997%) |
| **생성 모델** | 새로 학습하지 않음 — EXP-002의 TabDiff 합성 데이터를 재사용 |
| **평가 모델** | 없음 (분포 비교만 함, 분류기 없음) |
| **평가 축** | Fidelity (조건부 구조) |
| **한 줄 결론** | category 조건을 걸면 fraud 금액 분포의 KS Complement가 **0.48–0.78**로, category를 무시한 fraud 전체(0.864)보다 크게 낮다. 정상 거래는 0.92–0.99를 유지한다. Synthetic fraud의 11.1%는 Real에서 fraud가 0건인 (category, 금액 구간) 셀에 생성됐다 |

---

## 1. 왜 했나

EXP-002에서 `amt`의 전체 분포는 잘 맞았지만 (KS Complement 0.9890), fraud 조건에서는 0.8638로 떨어졌다. `amt`↔`is_fraud` 연관도 0.2223에서 0.1327로 약해졌다.
이번 실험은 한 단계 더 들어가 **제3의 조건 Z(`category`)까지 걸었을 때 Amount–Fraud 구조가 보존되는지** 확인한다.

> 질문: 합성 데이터가 `P(Amount)`를 보존하더라도, `P(Amount | Fraud, Category)`와 `P(Fraud | Amount 구간, Category)`까지 보존하는가?

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| EXP-002는 `P(Amount \| Fraud)`까지만 확인함 | Z = `category`를 추가해 `P(Amount \| Fraud, Z)`를 확인 |
| Amount 구간별 fraud 비율 분석(EXP-001 추가 분석)은 10k 데이터에만 있고 Z가 없음 | 같은 스크립트를 일반화(`--z-column`)해서 EXP-002 데이터에 적용 |
| Synthetic의 fraud 비율이 1.72배라서, fraud rate를 그대로 비교하면 prevalence 차이와 구조 차이가 섞임 | fraud 비율에 영향받지 않는 **lift**와 **`P(Category, bin \| Fraud)`**를 함께 계산 (무작위 downsampling은 쓰지 않음, §2.4 참고) |

사전 확인(2026-09-25, 정식 결과 아님): Real에서는 category마다 fraud 금액이 거의 하나의 Amount 구간에 몰려 있었고, Synthetic은 여러 구간에 퍼져 있었다.

---

## 2. 설정 한눈에 보기

### 2.1 데이터셋

| 비교 대상 | 파일 | Rows | Normal | Fraud | Fraud 비율 |
|---|---|---:|---:|---:|---:|
| Real (TabDiff 실제 학습분) | `TabDiff/data/fraud_detection/train.csv` | 1,050,306 | 1,044,207 | 6,099 | 0.581% |
| Synthetic | `data/synthetic/fraud_detection/tabdiff_final_1167007.csv` | 1,167,007 | 1,155,374 | 11,633 | 0.997% |

- 분할과 전처리는 EXP-002와 같다 ([EXP-002 §2.1](EXP-002_fraud_detection.md)). Privacy Holdout과 External Real Test는 **읽지 않는다**.
- 사용 컬럼: `amt` (Amount), `is_fraud` (target), `category` (Z, 14개 값).

### 2.2 분석 단계

| 단계 | 분포 | 무엇을 보나 |
|---|---|---|
| A | `P(Amount)` | 전체 금액 분포 (EXP-002 marginal 결과를 참조) |
| B | `P(Amount \| Fraud)` | 정상/사기별 금액 분포 |
| C | `P(Amount \| Category)` | 업종별 금액 분포 |
| **D (주)** | `P(Amount \| Fraud, Category)` | 업종 × 정상/사기별 금액 분포 |
| **E (주)** | `P(Fraud \| Amount 구간, Category)` | 업종 × 금액 구간별 사기 비율 (heatmap) |

### 2.3 Amount 구간 (Real 기준으로 고정)

| 구분 | 경계 기준 | 구간 (Real 분위수) |
|---|---|---|
| 주 분석 | Real 전체 `amt`의 분위수 (global) | 0–50% · 50–75% · 75–90% · 90–95% · 95–100% |
| 보조 분석 | category별 Real `amt`의 분위수 (within-category) | 같은 분위수 수준을 category 안에서 계산 |

- 경계는 Real에서만 계산하고 Synthetic에 그대로 적용한다. Real 범위를 벗어난 Synthetic 값은 `UNDERFLOW` / `OVERFLOW`로 따로 센다.

### 2.4 평가지표

| 단계 | 지표 | 방향 | 표본 기준 |
|---|---|:---:|---|
| C, D | KS Complement | ↑ | subgroup의 Real n ≥ 50 **그리고** Synthetic n ≥ 50 이면 `ok`, 아니면 `insufficient_sample` (결과는 모두 저장) |
| C, D | Wasserstein distance | ↓ | 〃 |
| C, D | 평균 · Q50 · Q75 · Q90 · Q95 차이 (Synthetic − Real) | 0에 가까울수록 | 〃 |
| E | Fraud rate `P(Fraud \| bin, category)` 와 그 차이 | 같을수록 | 셀 **전체** 행 수가 Real · Synthetic 모두 ≥ 100 이면 `ok` (결과는 모두 저장) |
| E | **Fraud-rate lift** = 셀 fraud rate ÷ 해당 데이터 전체 fraud rate | 같을수록 | 〃 |
| E | **`P(Category, bin \| Fraud)`** (정상 그룹도 같이 계산) 와 TVD / JSD | TVD·JSD ↓ | — |

- **random downsampling 대신 lift를 쓰는 이유**: Synthetic fraud 행을 무작위로 줄여도 `P(Amount | Fraud, Z)`의 기댓값은 바뀌지 않는다 (표본 수만 줄어든다). lift와 `P(Category, bin | Fraud)`는 전체 fraud 비율로 나누거나 fraud 안에서만 계산하는 값이라 prevalence 차이의 영향을 받지 않는다.
- **Bootstrap 95% CI** (percentile, seed 42, 1,000회)
  - C, D: subgroup 안에서 Real과 Synthetic을 각각 복원추출한다.
  - E: Real과 Synthetic 전체를 각각 복원추출한다. 셀 개수에 대한 multinomial 추출과 수학적으로 같다.

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-25 | 사전 확인: category별 fraud 표본 수, 구간별 분포 | (임시 확인, 저장 안 함) | — | ✅ |
| 2026-09-25 | 스크립트 일반화: EXP-001 분석을 `--z-column` · 경로 · 컬럼명 · 분위수 인자로 확장. `_10k.py`는 EXP-001 인자만 넘기는 wrapper로 변경 | `evaluate_amount_fraud_structure.py`, `evaluate_amount_fraud_structure_10k.py` | — | ✅ |
| 2026-09-25 | 검증: wrapper로 EXP-001을 재실행 → 기존 결과 CSV 8개와 README가 byte 단위로 동일 (`run_metadata.json`은 필드만 추가됨). KS 직접 구현 = scipy `ks_2samp`, bin labeling = `pd.cut`. `n_jobs` 1 / 16 결과 동일 | (scratchpad에서 실행) | — | ✅ |
| 2026-09-25 | 본 실행: C · D · E (global / within-category bin), bootstrap 1,000회 (약 1분) | `evaluate_amount_fraud_structure.py` (명령은 §8) | `results/fidelity/fraud_detection/amount_fraud_structure_category/` | ✅ |

---

## 4. 결과

> 방향: **↑** 클수록 좋음 · **↓** 작을수록 좋음. 차이(gap)는 Synthetic − Real. 괄호는 bootstrap 95% CI.
> 출처: `results/fidelity/fraud_detection/amount_fraud_structure_category/` (`README.md`에 전체 요약)

### 4.1 단계별 요약 (A → D)

| 단계 | 분포 | KS Complement | 출처 |
|---|---|---|---|
| A | `P(amt)` | 0.9890 | EXP-002 `results/fidelity/fraud_detection/marginal/` |
| B | `P(amt \| Normal)` / `P(amt \| Fraud)` | 0.9895 / **0.8638** | `class_amount_distribution_summary.csv` (1 − KS) |
| C | `P(amt \| category)`, 14개 | min 0.9156 (`travel`) · median 0.9746 · max 0.9896 | `z_amount_conditional.csv` (group=all) |
| D | `P(amt \| Normal, category)`, 14개 | min 0.9155 · median 0.9742 · max 0.9874 | 〃 (group=normal) |
| **D** | **`P(amt \| Fraud, category)`, 14개** | **min 0.4797 · median 0.6453 · max 0.7794** | 〃 (group=fraud) |

- 14개 category 모두 fraud n ≥ 50 기준을 통과했다 (Real 최소 98건 `travel`, Synthetic 최소 133건).

### 4.2 D: `P(amt | Fraud, category)` — KS Complement 낮은 순

| category | Real n | Syn n | KS Comp ↑ | Wasserstein ↓ | ΔQ50 | ΔQ90 |
|---|---:|---:|---|---:|---:|---:|
| home | 156 | 308 | 0.4797 [0.4087, 0.5381] | 85.5 | −56.0 | +42.1 |
| health_fitness | 113 | 237 | 0.4953 [0.4125, 0.5570] | 26.0 | +6.0 | +55.3 |
| entertainment | 177 | 550 | 0.6058 [0.5602, 0.6404] | 120.3 | −56.3 | −6.2 |
| misc_net | 738 | 918 | 0.6235 [0.5854, 0.6548] | 178.1 | −62.0 | +44.0 |
| food_dining | 125 | 388 | 0.6418 [0.5801, 0.6675] | 54.1 | +1.4 | +102.7 |
| grocery_net | 110 | 263 | 0.6426 [0.5733, 0.6950] | 29.5 | −0.2 | +94.6 |
| misc_pos | 206 | 928 | 0.6449 [0.5764, 0.7177] | 107.4 | +26.0 | −311.8 |
| kids_pets | 190 | 296 | 0.6457 [0.5844, 0.6960] | 21.7 | −0.3 | +43.2 |
| personal_care | 185 | 295 | 0.6934 [0.6041, 0.7454] | 17.6 | +3.8 | +24.4 |
| grocery_pos | 1,395 | 1,884 | 0.6967 [0.6697, 0.7182] | 47.1 | −12.5 | +46.0 |
| travel | 98 | 133 | 0.7019 [0.6090, 0.7675] | 20.6 | −0.1 | +28.9 |
| shopping_net | 1,398 | 2,451 | 0.7051 [0.6775, 0.7236] | 258.8 | −63.1 | +23.6 |
| shopping_pos | 691 | 2,007 | 0.7443 [0.7134, 0.7634] | 225.8 | −35.2 | +40.9 |
| gas_transport | 517 | 975 | 0.7794 [0.7495, 0.8019] | 19.9 | +0.4 | +39.3 |

Q75 · Q95 · 평균 차이와 모든 지표의 CI는 `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`에 있다.

### 4.3 E: `P(Fraud | amt 구간, category)`

**전체 fraud 비율** Real 0.581% [0.567, 0.595] → Synthetic 0.997% [0.979, 1.013] (`z_bin_distances_global.csv`)

**category별 fraud rate와 lift** (금액 구간 전체, `z_bin_fraud_rates_global.csv`의 `amount_bin=ALL`)

| category | Real rate | Syn rate | 배율 | Real lift | Syn lift | lift gap 95% CI |
|---|---:|---:|---:|---:|---:|---|
| misc_net | 1.44% | 1.60% | 1.11 | 2.48 | 1.61 | [−1.07, −0.68] |
| travel | 0.30% | 0.36% | 1.21 | 0.51 | 0.36 | [−0.27, −0.04] |
| grocery_pos | 1.39% | 1.68% | 1.21 | 2.40 | 1.69 | [−0.84, −0.58] |
| kids_pets | 0.21% | 0.29% | 1.39 | 0.36 | 0.29 | [−0.13, −0.01] |
| personal_care | 0.25% | 0.36% | 1.44 | 0.43 | 0.36 | [−0.14, −0.00] |
| shopping_net | 1.77% | 2.84% | 1.60 | 3.05 | 2.85 | [−0.37, −0.02] |
| gas_transport | 0.49% | 0.82% | 1.68 | 0.84 | 0.82 | [−0.10, +0.07] |
| home | 0.16% | 0.28% | 1.77 | 0.27 | 0.28 | [−0.05, +0.06] |
| health_fitness | 0.16% | 0.30% | 1.87 | 0.28 | 0.31 | [−0.04, +0.09] |
| grocery_net | 0.30% | 0.63% | 2.12 | 0.51 | 0.63 | [−0.01, +0.24] |
| shopping_pos | 0.73% | 1.95% | 2.66 | 1.26 | 1.95 | [+0.58, +0.82] |
| food_dining | 0.17% | 0.47% | 2.80 | 0.29 | 0.47 | [+0.11, +0.25] |
| entertainment | 0.23% | 0.65% | 2.82 | 0.40 | 0.66 | [+0.18, +0.34] |
| misc_pos | 0.32% | 1.31% | 4.10 | 0.55 | 1.31 | [+0.66, +0.87] |

**`P(category, 구간 | class)` 거리** (Real vs Synthetic, `z_bin_distances_*.csv`)

| 구간 기준 | 그룹 | TVD ↓ | JSD ↓ | TVD of `P(category \| class)` ↓ |
|---|---|---|---|---|
| global (주) | Normal | 0.0184 [0.0179, 0.0202] | 0.0011 | 0.0062 [0.0051, 0.0075] |
| global (주) | **Fraud** | **0.2192 [0.2061, 0.2334]** | **0.0830** | **0.1437 [0.1327, 0.1595]** |
| within-category (보조) | Normal | 0.0244 [0.0235, 0.0260] | 0.0015 | 0.0062 |
| within-category (보조) | **Fraud** | **0.2609 [0.2490, 0.2750]** | **0.1178** | 0.1437 |

**셀 단위 요약** (category 14 × 금액 구간 5 + UNDERFLOW/OVERFLOW = 98셀)

| 항목 | global (주) | within-category (보조) |
|---|---:|---:|
| 셀 상태 ok / insufficient / empty | 65 / 3 / 30 | 70 / 0 / 28 |
| Real에서 fraud가 1건 이상인 셀 | 19 | 22 |
| Real fraud 0건 셀에 들어간 Synthetic fraud 비율 | **11.1%** (1,295건) | 14.9% (1,727건) |
| ok 셀 중 lift gap CI가 0을 포함하지 않는 셀 | 58 / 65 | 61 / 70 |

`empty`는 대부분 UNDERFLOW/OVERFLOW 행이다 (Synthetic `amt`가 Real 범위 안에 있음).

**|lift gap|이 가장 큰 ok 셀 (global)**: 상위 4개 모두 최고 금액 구간(>$196.06)에서 Synthetic lift가 더 낮다. `misc_net` 23.4 → 14.0, `shopping_net` 30.9 → 23.3, `home` 12.9 → 5.9, `grocery_pos` 22.5 → 17.2. 반대로 `food_dining` B05는 Real fraud 0건(lift 0)인데 Synthetic lift는 4.18이다. 전체 목록은 `README.md`와 `z_bin_fraud_rates_global.csv`.

---

## 5. 관찰 · 해석

**관찰** (수치로 확인된 것)
1. **조건이 추가될수록 fraud 쪽 품질만 떨어진다.** KS Complement가 fraud 전체 0.864 → category별 fraud 0.48–0.78 (중앙값 0.645)이다. 같은 조건의 정상 거래는 0.92–0.99, category 조건만 건 경우도 0.92–0.99를 유지한다.
2. 14개 category **모두**에서 fraud 금액 KS Complement의 CI 상한이 0.81 미만이다. 즉 특정 category 몇 개만의 문제가 아니다.
3. **Real의 fraud는 소수의 (category, 금액 구간) 셀에 몰려 있다** (98셀 중 19셀). Synthetic은 fraud의 11.1%를 Real에서 fraud가 0건인 셀에 생성했다 (예: `food_dining` > $196 구간, `gas_transport`의 고액 구간).
4. **최고 위험 셀의 위험도가 약해졌다.** Real에서 lift가 가장 높은 셀(`shopping_net`, `misc_net`, `grocery_pos`, `home`의 > $196 구간)은 Synthetic lift가 모두 더 낮다.
5. **fraud 과대 생성은 category마다 다르다.** fraud rate 배율이 `misc_net` 1.11배 ~ `misc_pos` 4.10배다. lift로 보면 Real에서 고위험인 category(`misc_net`, `grocery_pos`)는 낮아지고, 저위험 category 일부(`misc_pos`, `shopping_pos`, `entertainment`, `food_dining`)는 높아져서 category 간 위험 차이가 줄었다.
6. prevalence에 영향받지 않는 `P(category, 구간 | class)`로 봐도 fraud의 TVD는 0.219로 정상 거래(0.018)의 약 12배다. 이 차이는 전체 fraud 비율 차이(1.72배)만으로는 설명되지 않는 구조 차이다.
7. 보조 분석(category별 구간)에서도 같은 방향이다 (fraud TVD 0.261, 정상 0.024).

**해석** (추정 — 단정하지 않음)
- 관찰 1 · 3 · 4를 종합하면, TabDiff는 Real에서 category마다 다른 fraud 금액 범위를 **하나의 평균적인 fraud 금액 분포처럼** 생성하고 있을 가능성이 있다. fraud 전체로 합치면 category 간 차이가 서로 상쇄돼 KS가 0.864로 보이지만, category를 나누면 드러난다 (Simpson형 가림 효과). 이 설명은 아직 가설이며 모델 내부를 직접 확인하지 않았다.
- EXP-002의 "높은 marginal fidelity가 target-conditional 구조 보존을 보장하지 않는다"는 관찰이 3-way 조건에서 더 강하게 나타난다. 다만 **Sparkov 한 개 데이터셋 · TabDiff 한 번의 학습 결과**이므로 일반화하지 않는다.
- TSTR PR-AUC 유지율이 95.2%로 높았던 것과 이 구조 손상이 함께 나타난 이유(분류기가 이 셀들에 덜 의존하는지 등)는 확인하지 않았다.

---

## 6. 한계 · 이슈

- Sparkov는 **시뮬레이션** 데이터다. category별 fraud 금액 패턴은 시뮬레이터의 생성 규칙일 가능성이 크므로, 결과는 "생성 모델이 이 규칙을 재현하는가"로 해석한다. 실제 금융 데이터로 일반화하지 않는다.
- 다중 비교: 14개 category × 2개 그룹, 셀 수십 개를 동시에 본다. 모든 결과를 저장하고 CI와 함께 보고하며, 차이가 큰 category만 골라 결론 내리지 않는다.
- **fraud 0건 셀의 CI**: percentile bootstrap으로는 Real fraud가 0건인 셀의 rate · lift CI가 [0, 0]이 되어 불확실성이 과소평가된다. 그래서 "lift gap CI가 0을 포함하지 않는 셀" 개수(58/65)는 이 영향을 받는다. 필요하면 rate에 Clopper–Pearson 같은 exact 구간을 추가로 계산한다.
- subgroup bootstrap은 subgroup 크기를 고정한 조건부 bootstrap이다 (EXP-002 conditional 분석과 같은 방식).
- 금액 구간 경계(분위수 0.5 / 0.75 / 0.9 / 0.95)는 사전에 정했고 결과를 본 뒤 바꾸지 않았다. 다른 경계에서의 민감도는 확인하지 않았다.

---

## 7. 다음 단계 (TODO)

- [ ] Z = `transaction_hour` (후속)
- [ ] 그림 2개: category별 fraud 금액 KS Complement 막대그래프, category × 금액 구간 fraud lift heatmap (Real / Synthetic)
- [ ] (선택) fraud 0건 셀용 exact 이항 구간, 금액 구간 경계 민감도 확인
- [x] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md` 실험 목록 · 비교표에 추가 (2026-09-25)

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | bootstrap 42 (subgroup과 셀마다 `SeedSequence`로 파생) |
| 입력 | EXP-002와 같은 Real / Synthetic 파일 (§2.1) |
| 결과 위치 | `results/fidelity/fraud_detection/amount_fraud_structure_category/` (로그 `run.log`, 설정 `run_metadata.json`) |
| 실행 명령 | `python scripts/evaluate_amount_fraud_structure.py --real-path TabDiff/data/fraud_detection/train.csv --synthetic-path data/synthetic/fraud_detection/tabdiff_final_1167007.csv --output-dir results/fidelity/fraud_detection/amount_fraud_structure_category --amount-column amt --bin-quantiles 0.5,0.75,0.9,0.95 --z-column category --min-subgroup-n 50 --min-cell-n 100 --n-bootstrap 1000 --seed 42 --n-jobs 16` (CPU만 사용) |
| 환경 | conda env `tabdiff` · Python 3.10.19 · pandas 2.3.3 · numpy 1.26.4 · scipy 1.15.3 |
