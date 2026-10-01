# EXP-004 · fraud_detection — Fraud 조건부 분포 보존 screening (X × Fraud × Z)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-25 ~ 2026-09-25 |
| **상태** | ✅ 완료 |
| **데이터셋** | EXP-002 · EXP-003과 동일 — TabDiff 실제 학습분 1,050,306 rows (fraud 0.581%) vs Synthetic 1,167,007 rows (fraud 0.997%) |
| **생성 모델** | 새로 학습하지 않음 — EXP-002의 TabDiff 합성 데이터를 재사용 |
| **평가 모델** | 없음 (분포 비교 + permutation 검정) |
| **평가 축** | Fidelity (조건부 구조) |
| **한 줄 결론** | 5개 조합 **모두**에서 fraud의 excess D가 정상보다 컸다. 그중 **Amount × Category(S1)의 fraud excess D가 0.272로 가장 두드러진다** (Z 없는 fraud Amount 0.123의 2배 이상). Amount × hour/gender는 Z 없는 수준(0.107/0.118)과 비슷했고, age · city_pop × category는 작았다 (0.042/0.026) |

---

## 1. 왜 했나

EXP-003에서 `P(amt | Fraud, category)`의 KS Complement는 0.48–0.78이었다. 같은 조건의 정상 거래는 0.92–0.99를 유지했다.
이번 실험의 목적은 **이 현상이 Amount × Category라는 특정 조합에만 있는지, 아니면 더 넓은 fraud 조건부 분포 문제인지** 확인하는 것이다.
"KS가 낮은 조합 찾기"가 목적이 아니다. 그래서 조합과 요약 규칙을 실행 전에 고정하고 결과는 전부 보고한다.

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| EXP-003은 X = `amt`, Z = `category` 한 조합만 봄 | X를 고정하고 Z를 바꾸는 조합 2개, Z를 고정하고 X를 바꾸는 조합 2개를 추가 |
| KS Complement는 표본 크기에 따라 달라짐. 분포가 같아도 fraud subgroup(n≈100)에서는 약 0.89–0.92가 나옴 (2026-09-25 사전 확인) → Z마다 fraud n이 달라 그대로 비교할 수 없음 | subgroup별로 Real/Synthetic 표본 크기를 그대로 둔 **permutation null**로 **excess D**와 tail probability를 계산 |
| 여러 subgroup을 동시에 검정함 | BH-FDR 보정 p-value를 함께 저장 |

---

## 2. 설정 한눈에 보기

### 2.1 데이터

| 비교 대상 | 파일 | Rows | Fraud |
|---|---|---:|---:|
| Real (TabDiff 실제 학습분) | `TabDiff/data/fraud_detection/train.csv` | 1,050,306 | 6,099 (0.581%) |
| Synthetic | `data/synthetic/fraud_detection/tabdiff_final_1167007.csv` | 1,167,007 | 11,633 (0.997%) |

Privacy Holdout과 External Real Test는 읽지 않는다.

### 2.2 사전 고정한 조합 (5개, 실행 전에 확정 · 결과를 본 뒤 추가하거나 빼지 않음)

| ID | X (수치형) | Z (조건) | Z 값 개수 | Real fraud n 최소 | 역할 |
|---|---|---|---:|---:|---|
| S1 | `amt` | `category` | 14 | 98 | **EXP-003 reference case** (같은 데이터 · 설정을 permutation null과 함께 재실행) |
| S2 | `amt` | `transaction_hour` | 24 | 31 (7개 값이 n < 50) | X 고정, Z 변경 |
| S3 | `amt` | `gender` | 2 | 3,037 | X 고정, Z 변경 |
| S4 | `age` | `category` | 14 | 98 | Z 고정, X 변경 |
| S5 | `city_pop` | `category` | 14 | 98 | Z 고정, X 변경 (**§6 사전 명시 한계** 참고) |

각 조합마다 `P(X | Normal, Z)`와 `P(X | Fraud, Z)`를 Z 값별로 비교한다. `P(X | Z)` (group = all)도 저장하지만 primary summary에는 넣지 않는다.

### 2.3 지표

subgroup = (조합, Z 값, group). Real n = r, Synthetic n = s.

| 지표 | 정의 | 방향 |
|---|---|:---:|
| **D** (KS distance) | Real vs Synthetic 두 표본 KS 통계량 | ↓ |
| null D | Real과 Synthetic을 합친 뒤 무작위로 r개 / s개로 다시 나눠 계산한 D. **표본 크기 (r, s)를 그대로 유지**, B = 10,000회 | — |
| **excess D** | D − mean(null D). 표본 크기로 설명되는 부분을 뺀 차이 | ↓ (0 = 표본 크기만큼의 차이) |
| **p_perm** | permutation tail probability = (1 + #{null D ≥ D}) / (1 + B). 최소값 ≈ 1e−4 | — |
| p_BH (primary) | primary subgroup(§2.4)에 대해 **group별로** 5개 조합 전체를 한 family로 묶은 BH-FDR 보정값 | — |
| p_BH (run 내) | 한 조합 안에서 group별로 계산한 BH 보정값 (모든 subgroup 포함, 보조) | — |
| 참고 | KS Complement, Wasserstein, 분위수 차이, bootstrap CI (EXP-003과 같음) | |

### 2.4 요약 규칙 (사전 고정)

- **Primary subgroup**: Real n ≥ 50 **그리고** Synthetic n ≥ 50. primary summary에는 이것만 넣는다. 결과 파일에는 모든 subgroup을 저장한다.
- 조합 × group(normal / fraud)마다 요약한다.
  - **주 요약값**: primary subgroup의 excess D **중앙값**
  - 보조: Real n 가중 평균 excess D, D 중앙값, null D 평균의 중앙값, p_BH(primary) < 0.05인 subgroup 비율, KS Complement 중앙값 (참고용)
  - 대비: fraud 중앙값 excess D − normal 중앙값 excess D
- 결과를 해석하는 틀 (제안 단계에서 정함). 어느 경우에 해당하는지는 수치를 보고 판단하며, 경계값은 정하지 않았다.

| 관찰 패턴 | 해석 후보 |
|---|---|
| S1만 fraud excess D가 크고 S2–S5는 작음 | Amount × Category 조합 특유의 문제 |
| S1–S3 (X = amt)에서 fraud excess D가 큼 | Z와 관계없이 fraud의 Amount 구조 문제 |
| S1 · S4 · S5 (Z = category)에서 fraud excess D가 큼 | Category가 구조적 병목 |
| 대부분의 조합에서 fraud excess D가 normal보다 큼 | fraud 조건부 구조를 넓게 놓치는 패턴 |

### 2.5 실행

- 스크립트: `scripts/evaluate_amount_fraud_structure.py`에 `--n-permutations` 추가. `--conditional-only`로 C/D 단계만 실행한다 (금액 구간 분석은 X = amt 전용이라 생략). 이 스크립트의 "amount"는 분석 대상 X 컬럼을 뜻한다.
- 집계: `scripts/summarize_conditional_screening.py`
- bootstrap 1,000회 (EXP-003과 동일), permutation 10,000회, seed 42

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-25 | 사전 확인: permutation null KS (category별 fraud, 200회). 분포가 같을 때의 KS Complement 평균이 0.890 (n=98) ~ 0.971 (n=1,398) | (임시 확인, 저장 안 함) | — | ✅ |
| 2026-09-25 | 조합 · 지표 · 요약 규칙 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-25 | 스크립트 확장: `--n-permutations` (subgroup별 permutation null, excess D, p_perm, run 내 BH), `--conditional-only`. 집계 스크립트와 실행 스크립트 추가 | `evaluate_amount_fraud_structure.py`, `summarize_conditional_screening.py`, `run_conditional_screening_exp004.sh` | — | ✅ |
| 2026-09-25 | 검증 (결과는 scratchpad, 저장 안 함) | — | — | ✅ |
| 2026-09-25 | 본 실행: S1–S5 + 집계 (n_jobs 8, 약 15분) | `run_conditional_screening_exp004.sh` | `results/fidelity/fraud_detection/conditional_screening/` (조합별 폴더 + `summary/`) | ✅ |
| 2026-09-25 | **사후(post-hoc) 참고값**: Z 없이 본 `P(X \| class)`의 excess D (X = amt · age · city_pop, B=10,000). 사전 고정 항목이 아니며, S1–S3를 비교할 기준선이 필요해서 결과를 본 뒤 추가함 | `evaluate_no_z_permutation_baseline.py` | `results/fidelity/fraud_detection/conditional_screening/posthoc_no_z_baseline/` | ✅ |

**검증 내용**
- permutation 옵션을 끈 채로 EXP-001 · EXP-003을 재실행 → 결과 CSV와 README가 기존 파일과 byte 단위로 동일
- label 재배치 방식 KS = scipy `ks_2samp` (tie가 많은 데이터 포함, 관측값과 null 모두)
- null 상태 calibration (lognormal, 300회, B=200): P(p<0.05) = 0.050, 평균 p = 0.496
- BH 계산이 직접 계산과 일치
- `n_jobs` 1 / 4 결과 동일 (10% 표본, B=1,500으로 나머지 chunk 포함)

---

## 4. 결과

> 출처: `results/fidelity/fraud_detection/conditional_screening/summary/` (`screening_contrast.csv`, `screening_summary.csv`, `screening_all_subgroups.csv`), 사후 참고값은 `results/fidelity/fraud_detection/conditional_screening/posthoc_no_z_baseline/no_z_excess_d.csv`
> excess D ↓ (0 = 표본 크기로 설명되는 만큼만 차이). "BH 유의" = p_BH(primary) < 0.05.

### 4.1 Primary summary (사전 고정 규칙: primary subgroup의 excess D 중앙값)

| ID | X × Z | Fraud primary / 전체 | **Fraud excess D 중앙값** | Normal excess D 중앙값 | **Fraud − Normal** | Fraud BH 유의 | Normal BH 유의 |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | amt × category (EXP-003 reference) | 14 / 14 | **0.272** | 0.021 | **+0.251** | 14 / 14 | 14 / 14 |
| S2 | amt × transaction_hour | 17 / 24 | 0.107 | 0.009 | +0.098 | 15 / 17 | 22 / 24 |
| S3 | amt × gender | 2 / 2 | 0.118 | 0.009 | +0.109 | 2 / 2 | 2 / 2 |
| S4 | age × category | 14 / 14 | 0.042 | 0.027 | +0.015 | 9 / 14 | 14 / 14 |
| S5 | city_pop × category | 14 / 14 | 0.026 | 0.022 | +0.005 | 5 / 14 | 14 / 14 |

보조 요약 (`screening_summary.csv`)

| ID | Fraud: Real n 가중 평균 excess D | Fraud excess D 범위 | Fraud: D 중앙값 / null D 평균의 중앙값 | Fraud KS Complement 중앙값 (참고) |
|---|---:|---|---|---:|
| S1 | 0.270 | 0.174 ~ 0.437 | 0.355 / 0.077 | 0.645 |
| S2 | 0.136 | 0.006 ~ 0.202 | 0.212 / 0.116 | 0.788 |
| S3 | 0.118 | 0.067 ~ 0.169 | 0.137 / 0.019 | 0.863 |
| S4 | 0.063 | 0.007 ~ 0.262 | 0.111 / 0.070 | 0.889 |
| S5 | 0.026 | −0.033 ~ 0.078 | 0.099 / 0.076 | 0.901 |

### 4.2 사후 참고값: Z 없이 본 excess D (사전 고정 아님)

| X | Fraud excess D | Normal excess D |
|---|---:|---:|
| amt | 0.123 | 0.009 |
| age | 0.074 | 0.020 |
| city_pop | 0.034 | 0.019 |

모두 p_perm = 1e−4 (최소값)

### 4.3 조합별 세부 (fraud 그룹)

- **S1**: 14개 category 모두 BH 유의. excess D 0.174 (`gas_transport`) ~ 0.437 (`home`).
- **S2**: fraud가 많은 심야 시간대(22 · 23 · 0–3시, n 497–1,568)의 excess D는 0.083–0.173이다. 낮 시간대 primary(n 50–71)는 0.006–0.202로 편차가 크다. 13시(0.014)와 15시(0.006)는 BH 유의가 아니다. n < 50인 7개 시간대(4 · 6–11시)는 primary에서 빠졌다 (excess D 0.031–0.070, p_perm 0.08–0.25, 결과 파일에 저장됨).
- **S3**: M 0.169, F 0.067. 두 성별 모두 BH 유의지만 차이가 크다.
- **S4**: category마다 편차가 크다. `misc_pos` 0.262, `home` 0.191, `health_fitness` 0.144, `kids_pets` 0.107이 크고, 나머지는 0.08 이하다. `food_dining`, `grocery_net`, `entertainment`, `travel`, `personal_care`는 BH 유의가 아니다.
- **S5**: 최대 0.078 (`home`). 14개 중 5개만 BH 유의다.

---

## 5. 관찰 · 해석

**관찰** (수치로 확인된 것)
1. **5개 조합 모두 fraud의 excess D 중앙값이 정상보다 크다.** 다만 차이의 크기는 +0.005 (S5) ~ +0.251 (S1)로 크게 다르다.
2. **S1 (amt × category)이 가장 두드러진다.** fraud excess D 중앙값 0.272는 Z 없이 본 fraud `amt`(0.123, 사후 참고값)의 2배 이상이다. 14개 category 중 가장 작은 값(0.174)도 0.123보다 크다.
3. **X = amt에서 Z만 바꾼 S2 (hour) 0.107과 S3 (gender) 0.118은 Z 없는 fraud `amt`의 0.123과 비슷한 수준이다.** 즉 hour나 gender로 나눠도 fraud `amt`의 차이가 더 커지지 않았다.
4. **Z = category에서 X만 바꾼 S4 (age) 0.042와 S5 (city_pop) 0.026은 Z 없는 값(각각 0.074 / 0.034)보다 크지 않다.** 다만 S4는 일부 category(`misc_pos`, `home`, `health_fitness`)에서 0.14–0.26으로 컸다.
5. **정상 거래는 거의 모든 subgroup이 BH 유의하지만 excess D는 0.003–0.10 (중앙값 0.009–0.027)으로 작다.** 표본이 수만~수십만이라 작은 차이도 유의하게 나온다. 유의성과 차이의 크기를 구분해서 봐야 한다.

**해석** (추정 — 단정하지 않음)
- 사전에 정한 해석 틀(§2.4)에 대입하면, 결과는 **두 가지가 겹친 모습**에 가장 가깝다.
  - ① fraud의 Amount 분포 자체의 문제: Z와 관계없이 excess D가 약 0.11–0.12 수준 (S2 · S3 · Z 없음)
  - ② category를 조건으로 걸었을 때만 그 위에 더해지는 증폭 (S1)
- **"Category가 구조적 병목"이라는 해석은 약하다.** 같은 category 조건에서 age · city_pop의 excess D는 크지 않았다 (관찰 4). category가 문제인 곳은 주로 **Amount와 결합될 때**다.
- **"모델이 fraud 조건부 구조를 넓게 놓친다"는 해석은 일부만 지지된다.** fraud가 정상보다 나쁜 방향은 5개 조합 모두 같지만, age · city_pop에서는 그 차이가 작다.
- S1이 두드러지는 이유로는 Sparkov 시뮬레이터가 category별로 fraud 금액 범위를 따로 정해 두었을 가능성이 있다 (EXP-003 사전 확인: category마다 fraud 금액이 한 구간에 몰림). 즉 **Real에 강한 3-way 구조가 있는 곳에서 손실이 크다**는 설명이 가능하다. 다만 시뮬레이터 코드는 확인하지 않았다.
- S3의 M/F 차이(0.169 vs 0.067)와 S4의 일부 category에서 큰 값은 사전에 예상하지 않은 결과다. 탐색적 관찰로만 남긴다.

---

## 6. 한계 · 이슈

- **(사전 명시) S5 `city_pop` × `category`**: `city_pop`은 `city`에 거의 1:1로 붙은 값이다. EXP-002에서 `city`는 C2ST 구분 신호 1위(중요도 53.1%)였고, fraud 연관(Cramér's V)도 가장 크게 약해졌다(0.281 → 0.088). 그래서 S5의 차이는 **city/geography 구조가 재현되지 않은 영향과 섞여 있을 수 있다.** "fraud × category 조건부 구조 문제"의 독립 증거로 쓰지 않는다.
- **(사전 명시) S2 `transaction_hour`**: 24개 값 중 7개는 Real fraud n < 50이라 primary summary에서 빠진다 (결과 파일에는 저장).
- permutation null은 "Real과 Synthetic이 같은 분포에서 나왔다"는 가설 아래의 분포다. excess D는 표본 크기 효과를 뺀 **크기** 지표이고, p_perm은 그 차이가 우연인지 보는 지표다. 둘은 같은 것이 아니다.
- permutation을 10,000회 하므로 p_perm의 최소값은 약 1e−4다. 그보다 작은 p는 구분하지 못한다.
- EXP-003과 같은 한계가 적용된다: Sparkov 시뮬레이션 데이터 1개, TabDiff 1회 학습. 일반화하지 않는다.
- **Z 없는 기준선(§4.2)은 사후 분석이다.** 해석(관찰 2–4)이 이 기준선에 의존하므로, 다음 실험부터는 사전 고정 항목에 넣는다.
- 여러 Z의 subgroup excess D 중앙값과, 합친 분포(Z 없음)의 excess D는 정의가 다르다. 그래서 "Z 없음 대비 몇 배"는 대략적인 비교다.
- S2는 subgroup 크기가 50–1,568로 다양하다. 표본이 작은 낮 시간대는 excess D의 변동이 크다.

---

## 7. 다음 단계 (TODO)

- [ ] 다른 seed / 생성 모델 / 데이터셋으로 재현. 특히 S1의 증폭이 반복되는지 (TabDiff 재학습은 이 데이터에서 약 37시간)
- [ ] 재현 실험에서는 Z 없는 기준선을 사전 고정 항목에 포함
- [x] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md` 실험 목록 · 비교표에 추가 (2026-09-25)

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 42 (bootstrap · permutation 모두 `SeedSequence`로 subgroup과 chunk마다 파생. `n_jobs`와 무관) |
| 입력 | §2.1 |
| 결과 위치 | `results/fidelity/fraud_detection/conditional_screening/` — 조합별 `S*_<X>__<Z>/`, 집계 `summary/`, 사후 참고값 `posthoc_no_z_baseline/` |
| 실행 명령 | `CUDA_VISIBLE_DEVICES=4 bash scripts/run_conditional_screening_exp004.sh 8` (CPU만 사용). 사후 참고값: `python scripts/evaluate_no_z_permutation_baseline.py --real-path TabDiff/data/fraud_detection/train.csv --synthetic-path data/synthetic/fraud_detection/tabdiff_final_1167007.csv --output-dir results/fidelity/fraud_detection/conditional_screening/posthoc_no_z_baseline --columns amt age city_pop --n-permutations 10000 --seed 42 --n-jobs 8` |
| 환경 | conda env `tabdiff` · Python 3.10.19 · pandas 2.3.3 · numpy 1.26.4 · scipy 1.15.3 |
