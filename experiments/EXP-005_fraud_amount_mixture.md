# EXP-005 · fraud_detection — Synthetic fraud Amount 왜곡의 형태 (혼합 분해)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-25 ~ 2026-09-25 |
| **상태** | ✅ 완료 |
| **데이터셋** | EXP-002 ~ 004와 동일 — TabDiff 실제 학습분 1,050,306 rows (fraud 6,099) vs Synthetic 1,167,007 rows (fraud 11,633) |
| **생성 모델** | 새로 학습하지 않음 — EXP-002의 TabDiff 합성 데이터를 재사용 |
| **평가 모델** | 없음 (분포 분해 + bootstrap) |
| **평가 축** | Fidelity (조건부 구조 — 손상의 형태) |
| **한 줄 결론** | Synthetic fraud의 category별 Amount 분포는 Real fraud(같은 category) · 다른 category의 fraud · 같은 category 정상의 **단순 혼합만으로 충분히 설명되지 않는 형태로 변형**되었다. 혼합은 CDF 차이를 중앙값 83% 줄이지만 14개 category 모두 유의한 잔차가 남는다 (최대 CDF 차이 0.09–0.26). 정상 대조군은 w1 0.86–1.00. weight 해석은 탐색적 수준으로 제한한다 |

---

## 1. 왜 했나

EXP-003 · 004에서 `P(amt | Fraud, category)`의 손상이 다른 조합보다 특히 크다는 것을 확인했다 (fraud excess D 중앙값 0.272). 그러나 **어떤 방향으로 손상됐는지**는 아직 모른다.
EXP-003에서는 "category별 fraud 금액이 하나의 평균적인 fraud 분포로 평탄화됐다"는 가설을 적었다. 그런데 2026-09-25 사전 확인에서 일부 category는 Synthetic fraud가 **같은 category의 Real 정상 거래**에 더 가까운 신호가 나왔다 (예: `health_fitness`).

> 질문: category c의 Synthetic fraud 금액 분포는 다음 셋 중 무엇이 섞인 형태에 가까운가?
> ① 같은 category의 Real fraud (정상적인 재현) ② 다른 category들의 Real fraud (평탄화) ③ 같은 category의 Real 정상 (정상 쪽으로 이동)
> 그리고 이 세 가지 혼합으로 **설명되지 않는 부분**은 얼마나 되는가?

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| EXP-003의 "평탄화" 해석은 검증하지 않은 가설 | 평탄화와 정상 쪽 이동을 같은 모형 안에서 경쟁시켜 비교 |
| 사전 확인은 CDF 위 NNLS를 거칠게 맞춘 것 (합=1 제약 없음, 성분 겹침, CI 없음) | 합=1 제약 · 성분 중복 제거 · bootstrap CI · 재구성 오차 · 적합도 검정 · 대조군 |

---

## 2. 설정 한눈에 보기

### 2.1 데이터

| 비교 대상 | 파일 | Rows | Fraud |
|---|---|---:|---:|
| Real (TabDiff 실제 학습분) | `TabDiff/data/fraud_detection/train.csv` | 1,050,306 | 6,099 |
| Synthetic | `data/synthetic/fraud_detection/tabdiff_final_1167007.csv` | 1,167,007 | 11,633 |

Privacy Holdout과 External Real Test는 읽지 않는다. 사용 컬럼: `amt`, `category` (14개), `is_fraud`.

### 2.2 모형 (사전 고정)

category c, class y (target = fraud, 대조군 = normal), 반대 class ȳ에 대해 Synthetic 분포를 Real 분포 세 개의 혼합으로 근사한다.

```
F_Syn(amt | y, c) ≈ w1 · F_Real(amt | y, c)          ← 같은 class · 같은 category
                  + w2 · F_Real(amt | y, c' ≠ c)     ← 같은 class · 다른 category 전체 (c 제외)
                  + w3 · F_Real(amt | ȳ, c)          ← 반대 class · 같은 category
w1, w2, w3 ≥ 0,  w1 + w2 + w3 = 1
```

| 성분 | fraud (target)일 때 뜻 | normal (대조군)일 때 뜻 |
|---|---|---|
| w1 `same_class_same_z` | 제대로 재현됨 | 제대로 재현됨 |
| w2 `same_class_other_z` | **평탄화** (다른 category fraud 쪽으로) | 다른 category 정상 쪽으로 |
| w3 `other_class_same_z` | **정상 쪽으로 이동** | fraud 쪽으로 이동 |

- w2에서 c를 빼는 이유: fraud 전체에는 category c의 fraud가 최대 23% 들어 있어서 w1과 겹친다 (식별성 문제).
- **적합 방법**: 경험 CDF를 고정된 격자에서 계산하고, 제곱 오차 합(SSE)이 최소가 되는 simplex 위의 w를 찾는다. 3성분이라 7개 부분집합의 KKT 해를 모두 비교하는 정확해를 쓴다 (수치 최적화 아님).
- **격자**: (c, y)마다 네 분포(Synthetic, 세 성분) 각각의 분위수 0.005, 0.010, …, 0.995 (199개)를 합친 고유값. 모든 분포의 범위를 고르게 덮도록 정했다.

### 2.3 저장하는 지표 (모두 (c, y)별)

| 지표 | 정의 | 방향 |
|---|---|:---:|
| w1, w2, w3 | 적합 weight | — |
| weight 95% CI | bootstrap 1,000회: Synthetic과 세 성분을 각각 독립 복원추출 후 재적합, percentile | — |
| SSE_fit, RMSE_fit, maxdiff_fit | 적합한 혼합 CDF와 Synthetic CDF의 차이 (maxdiff = 격자 위 최대 절대 차이, KS 근사) | ↓ |
| SSE_same, maxdiff_same | w = (1, 0, 0), 즉 "같은 class · 같은 category Real 그대로"일 때의 차이 | 기준선 |
| **explained_fraction** | 1 − SSE_fit / SSE_same. 혼합이 기준선 대비 줄인 오차 비율 | ↑ |
| **GOF p** | parametric bootstrap 1,000회: 적합된 혼합에서 Synthetic과 같은 n을 뽑고 성분도 각자의 n으로 재추출해 재적합 → SSE* 분포. p = (1 + #{SSE* ≥ SSE_fit}) / (1 + B) | — |
| GOF p_BH | group(fraud / normal)별로 14개 category에 BH-FDR 보정 | — |

### 2.4 해석 규칙 (사전 고정)

- **"dominant" 같은 라벨은 붙이지 않는다.** weight는 CI와 함께 연속값으로만 보고한다. 경계값(0) 근처 weight의 bootstrap CI는 부정확할 수 있다.
- 적합도: **GOF p_BH < 0.05** 이면 "세 성분 혼합으로 충분히 설명되지 않음"으로 기록한다. explained_fraction과 maxdiff_fit도 같이 본다 (큰 n에서는 작은 차이도 유의해진다).
- 결과 해석 틀 (category마다, 정해진 경계값 없이 수치를 보고 판단)

| 패턴 | 해석 후보 |
|---|---|
| A: w2가 크고 적합이 좋음 | category별 fraud 구조가 평탄화됨 |
| B: w3가 크고 적합이 좋음 | Synthetic fraud가 같은 category 정상 쪽으로 이동함 |
| C: w1이 크지만 적합이 나쁨 (GOF 유의 · explained_fraction 작음) | 세 성분 혼합으로 설명되지 않는 다른 왜곡 |

- **대조군 (normal)**: 방법이 제대로 작동하면 w1 ≈ 1이어야 한다. 그렇지 않으면 fraud 결과의 해석을 보류한다.
- **(추가 규칙, 2026-09-25)** GOF p_BH < 0.05인 category의 w2 · w3는 평탄화 / 정상 쪽 이동의 증거로 쓰지 않는다. 적합이 나쁘면 왜곡이 엉뚱한 성분에 흡수될 수 있기 때문이다 (§3 검증의 금액 이동 시험).
  - 이 규칙은 설계를 고정한 **뒤**, 검증 결과를 보고 추가했다.
  - 추가할 때 smoke run(bootstrap · GOF 각 30회) 요약을 이미 본 상태였다 (fraud 14개 중 14개 GOF 유의, 정상 13개 유의). 따라서 완전한 사전 고정 규칙이 아니다.
- 전체 요약: fraud 그룹 14개 category의 weight 중앙값, Real fraud n 가중 평균 weight, GOF p_BH < 0.05 개수, explained_fraction 중앙값.

### 2.5 실행

- 스크립트: `scripts/evaluate_class_amount_mixture.py`
- bootstrap 1,000회, GOF 1,000회, seed 42
- CPU만 사용 (`CUDA_VISIBLE_DEVICES=4`)

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-25 | 사전 확인: 합=1 제약 없는 CDF NNLS (fraud 전체 = c 포함). weight 중앙값 같은 category fraud 0.70 / fraud 전체 0.06 / 같은 category 정상 0.12 | (임시 확인, 저장 안 함) | — | ✅ |
| 2026-09-25 | 설계 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-25 | 스크립트 작성 · 검증 (결과는 scratchpad, 저장 안 함) | `evaluate_class_amount_mixture.py` | — | ✅ |
| 2026-09-25 | 본 실행: 14 category × (fraud, normal 대조군), bootstrap 1,000 · GOF 1,000 (약 1분) | `evaluate_class_amount_mixture.py` (명령은 §8) | `results/fidelity/fraud_detection/amount_mixture_category/` | ✅ |

**검증 내용**
- simplex 정확해의 SSE가 SLSQP(시작점 3개)와 6e−15 이내로 일치 (200개 문제, 성분이 거의 선형종속인 경우 포함)
- 격자 구간 개수로 만든 ECDF = 직접 계산한 ECDF
- **복원 시험**: 실제 Real 성분으로 weight를 아는 혼합을 만들고 (Synthetic과 같은 n, 성분도 재추출) 40회 반복
  - `health_fitness` (0.5, 0.2, 0.3) → 평균 추정 (0.496, 0.206, 0.298), CI coverage 0.92–0.98, GOF 기각률 0.00
  - `grocery_pos` (0.8, 0.1, 0.1) → (0.802, 0.101, 0.097), coverage 0.95–1.00, 기각률 0.03
  - `misc_pos` (0.1, 0.6, 0.3) → (0.093, 0.600, 0.307), coverage 0.92–0.95, 기각률 0.07
- **모형에 없는 왜곡**: `grocery_pos` Real fraud 금액을 1.15배로 이동 → GOF p = 0.005로 검출. 그러나 w2가 0.47로 가짜로 커짐 (§6 참고)
- `n_jobs` 1 / 4 결과 동일

---

## 4. 결과

> 출처: `results/fidelity/fraud_detection/amount_mixture_category/` — `mixture_weights.csv` (전체 표), `mixture_summary.csv`, `mixture_cdf_curves.csv` (그림용 CDF), `README.md`
> weight 괄호는 bootstrap 95% CI. GOF p의 최소값은 1/1001 ≈ 0.001.

### 4.1 요약

| 그룹 | w1 같은 class · 같은 category (중앙값) | w2 같은 class · 다른 category | w3 반대 class · 같은 category | explained_fraction 중앙값 | maxdiff: 기준선 → 적합 (중앙값) | GOF p_BH < 0.05 |
|---|---:|---:|---:|---:|---|---:|
| **Fraud** | 0.659 | 0.100 | 0.175 | 0.834 | 0.354 → **0.132** | **14 / 14** |
| Normal (대조군) | 0.959 | 0.038 | 0.002 | 0.318 | 0.026 → 0.015 | 14 / 14 |

Real fraud n 가중 평균 (fraud): w1 0.655 · w2 0.205 · w3 0.141.

### 4.2 Fraud — category별 (w1 오름차순)

| category | Syn n | Real n | w1 같은 category fraud | w2 다른 category fraud | w3 같은 category 정상 | explained | maxdiff 기준선 → 적합 |
|---|---:|---:|---|---|---|---:|---|
| misc_pos | 928 | 206 | 0.000 [0.000, 0.117] | 0.313 [0.264, 0.348] | 0.687 [0.596, 0.715] | 0.64 | 0.354 → 0.151 |
| health_fitness | 237 | 113 | 0.301 [0.209, 0.393] | 0.000 [0.000, 0.000] | 0.699 [0.607, 0.790] | 0.95 | 0.501 → 0.109 |
| personal_care | 295 | 185 | 0.376 [0.295, 0.472] | 0.000 [0.000, 0.039] | 0.624 [0.527, 0.695] | 0.88 | 0.307 → 0.104 |
| home | 308 | 156 | 0.538 [0.484, 0.589] | 0.055 [0.000, 0.120] | 0.407 [0.346, 0.463] | 0.90 | 0.517 → 0.158 |
| misc_net | 918 | 738 | 0.540 [0.499, 0.584] | 0.460 [0.415, 0.501] | 0.000 [0.000, 0.004] | 0.83 | 0.377 → 0.122 |
| food_dining | 388 | 125 | 0.554 [0.509, 0.592] | 0.267 [0.217, 0.317] | 0.180 [0.122, 0.239] | 0.73 | 0.356 → 0.164 |
| kids_pets | 296 | 190 | 0.629 [0.549, 0.718] | 0.000 [0.000, 0.009] | 0.371 [0.282, 0.451] | 0.64 | 0.354 → 0.240 |
| shopping_pos | 2,007 | 691 | 0.689 [0.652, 0.727] | 0.311 [0.273, 0.348] | 0.000 [0.000, 0.000] | 0.86 | 0.256 → 0.086 |
| shopping_net | 2,451 | 1,398 | 0.704 [0.680, 0.728] | 0.296 [0.272, 0.320] | 0.000 [0.000, 0.000] | 0.93 | 0.294 → 0.089 |
| entertainment | 550 | 177 | 0.727 [0.674, 0.756] | 0.009 [0.000, 0.076] | 0.264 [0.217, 0.304] | 0.84 | 0.391 → 0.141 |
| travel | 133 | 98 | 0.730 [0.605, 0.833] | 0.154 [0.090, 0.241] | 0.115 [0.000, 0.256] | 0.60 | 0.298 → 0.143 |
| grocery_net | 263 | 110 | 0.733 [0.655, 0.803] | 0.115 [0.081, 0.154] | 0.152 [0.087, 0.229] | 0.65 | 0.357 → 0.261 |
| grocery_pos | 1,884 | 1,395 | 0.744 [0.728, 0.761] | 0.086 [0.061, 0.111] | 0.170 [0.147, 0.194] | 0.74 | 0.303 → 0.120 |
| gas_transport | 975 | 517 | 0.851 [0.815, 0.887] | 0.045 [0.031, 0.061] | 0.104 [0.062, 0.143] | 0.85 | 0.219 → 0.099 |

14개 모두 GOF p = 0.001 ~ 0.008 (p_BH ≤ 0.008). 적합 후 SSE는 GOF null SSE 중앙값의 최소 8.5배, 중앙값 29배다.

### 4.3 Normal 대조군

- w1 = 0.861 (`travel`) ~ 0.997 (`gas_transport`), 14개 중 12개가 ≥ 0.9
- 적합 후 maxdiff 0.009–0.038로 작다. 그래도 GOF는 14개 모두 유의하다 (n이 3만–12만이라 작은 차이도 검출됨).

### 4.4 (탐색) 잔차가 가장 큰 금액 위치 — fraud

`mixture_cdf_curves.csv`에서 |Synthetic CDF − 적합 CDF|가 가장 큰 격자점:
- Real 같은 category fraud의 1–99% 범위 **안**: `grocery_net` (+0.26 at $9.9), `kids_pets` (+0.24 at $18.0), `grocery_pos`, `home`, `shopping_pos`, `gas_transport`, `misc_pos`, `travel`
- 범위 **밖**: `entertainment` (−0.14 at $112, Real fraud $367–681), `misc_net` (−0.12 at $361, Real $629–1,027), `shopping_net` (−0.09 at $357, Real $788–1,247), `health_fitness` (+0.11 at $50.5, Real $15–26), `personal_care`, `food_dining`
- 한 가지 방향으로 모이지 않는다.

---

## 5. 관찰 · 해석

**관찰** (수치로 확인된 것)
1. **대조군이 기대대로 나왔다.** 정상 거래는 w1 중앙값 0.959, 적합 후 maxdiff ≤ 0.038. 따라서 fraud 결과의 해석을 보류할 이유는 없다 (§2.4).
2. **세 성분 혼합은 fraud 차이의 상당 부분을 줄인다.** explained_fraction 중앙값 0.83, maxdiff 중앙값 0.354 → 0.132.
3. **그러나 14개 category 모두 적합이 유의하게 나쁘다.** GOF p_BH ≤ 0.008, 적합 후 maxdiff 0.086–0.261. 정상 대조군(≤ 0.038)보다 훨씬 크다.
4. §2.4 추가 규칙에 따라 **w2 · w3는 평탄화 / 정상 쪽 이동의 증거로 쓰지 않는다.** 참고로 수치만 보면:
   - w3(정상 쪽)가 큰 곳: `health_fitness` 0.70, `misc_pos` 0.69, `personal_care` 0.62, `home` 0.41, `kids_pets` 0.37
   - w2(다른 category fraud 쪽)가 큰 곳: `misc_net` 0.46, `misc_pos` 0.31, `shopping_pos` 0.31, `shopping_net` 0.30, `food_dining` 0.27
5. 잔차가 가장 큰 금액 위치는 category마다 다르다. Real fraud 범위 안인 곳도 있고 밖인 곳도 있다 (§4.4).

**해석** (추정 — 단정하지 않음)
- 사전에 정한 틀(§2.4)로 보면 **14개 category 모두 패턴 C**다. 즉 "평탄화"(A)나 "정상 쪽 이동"(B) 중 하나로 설명되는 단순한 손상이 아니다. 세 Real 분포 어디에도 없는 모양이 함께 만들어진 것으로 보인다.
- 따라서 EXP-003에서 적은 "하나의 평균적인 fraud 분포로 평탄화" 가설은 **이 데이터에서 지지되지 않는다.** 사전 확인에서 본 "정상 쪽 이동" 신호도 적합이 나빠서 확인할 수 없다. 둘 다 부분적으로 섞여 있을 가능성은 남지만, 이 방법으로는 가를 수 없다.
- 실무적으로는 "Synthetic fraud의 category별 금액 분포가 Real에 없는 형태로 바뀐다"는 기술(description)까지만 말할 수 있다. 손상의 메커니즘은 모델 쪽 분석(예: 조건부 샘플링 실험)이 필요하다.

---

## 6. 한계 · 이슈

- 세 성분이 서로 비슷한 category에서는 weight 조합이 여러 개 가능하다 (식별성). CI 폭으로 드러나도록 했지만, 이런 category의 weight는 약하게 해석한다.
- 성분은 **Real 분포만** 쓴다. 모델이 Real에 없는 새로운 모양을 만들었다면 모두 잔차(패턴 C)로 나타난다.
- **적합이 나쁠 때는 weight를 믿을 수 없다** (검증에서 확인): 금액을 이동시킨 경우 GOF는 이를 검출했지만, 그 차이를 w2(평탄화 성분)가 0.47만큼 흡수했다. 그래서 GOF 유의한 category의 w2 · w3는 "평탄화" · "정상 쪽 이동"의 증거로 쓰지 않고, 적합이 좋은 category에서만 해석한다.
- 격자 위에서만 CDF를 비교하므로 maxdiff는 KS의 근사다.
- EXP-003 · 004와 같은 한계: Sparkov 시뮬레이션 1개, TabDiff 1회 학습. 일반화하지 않는다.

---

## 7. 다음 단계 (TODO)

- [ ] EXP-006: 구조 손상과 TSTR 손실(ΔFNR)의 셀 단위 연관 (사전 고정 후 진행)
- [x] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md`에 추가 (2026-09-25)
- [ ] EXP-007: class별 XGB-C2ST + wNMIS (논문에서 정의 확인 후 진행)

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 42 (`SeedSequence`로 (c, y)마다, 다시 bootstrap / GOF로 파생. `n_jobs`와 무관) |
| 입력 | §2.1 |
| 결과 위치 | `results/fidelity/fraud_detection/amount_mixture_category/` (로그 `run.log`, 설정 `run_metadata.json`) |
| 실행 명령 | `CUDA_VISIBLE_DEVICES=4 python scripts/evaluate_class_amount_mixture.py --real-path TabDiff/data/fraud_detection/train.csv --synthetic-path data/synthetic/fraud_detection/tabdiff_final_1167007.csv --output-dir results/fidelity/fraud_detection/amount_mixture_category --amount-column amt --z-column category --n-bootstrap 1000 --n-gof 1000 --seed 42 --n-jobs 8` (CPU만 사용) |
| 환경 | conda env `tabdiff` · Python 3.10.19 · pandas 2.3.3 · numpy 1.26.4 · scipy 1.15.3 |
