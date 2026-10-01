# EXP-007 · fraud_detection — Stronger fidelity metrics (wNMIS · XGB-C2ST) 전체 / class별

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-25 ~ 2026-09-26 |
| **상태** | ✅ 완료 |
| **데이터셋** | EXP-002와 동일 — TabDiff 실제 학습분 1,050,306 rows (fraud 6,099) vs Synthetic 1,167,007 rows (fraud 11,633) |
| **생성 모델** | 새로 학습하지 않음 — EXP-002의 TabDiff 합성 데이터를 재사용 |
| **평가 모델** | XGBoost (C2ST, 논문 설정) |
| **평가 축** | Fidelity (global / pairwise, 전체와 class별) |
| **한 줄 결론** | **class별 XGB-C2ST가 EXP-003/004의 결론을 multivariate 수준에서 지지한다**: 표본 수를 맞추면 Fraud AUC 0.838 vs Normal 0.524이고, 고카디널리티 컬럼을 빼도 Fraud 0.864로 유지된다. 반면 **wNMIS는 amt 구조를 보지 못한다** (등간격 10구간에서 amt가 거의 한 구간에 몰림). wNMIS 오차의 94–97%는 city/job/state 쌍에서 나온다 |

---

## 1. 왜 했나

Scassola et al. (UAI 2026, arXiv 2603.23016)은 기존 fidelity 지표(Trend류 pairwise 지표, logistic regression C2ST)가 너무 쉽게 포화된다고 지적하고 **wNMIS**와 **XGBoost C2ST**를 권한다. EXP-002의 SDMetrics Quality는 0.948로 높았지만, EXP-003 ~ 006은 fraud 조건부 구조에서 큰 차이를 보였다.

> 질문: 논문이 권하는 stronger metric은 (1) 전체 데이터에서 EXP-002 지표보다 차이를 더 드러내는가? (2) class별로 나눴을 때 fraud에서 차이가 더 큰가 (EXP-003/004의 조건부 mismatch를 multivariate 지표도 지지하는가)? (3) 그 차이는 고카디널리티 컬럼(city/job/merchant/state) 때문인가?

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| EXP-002 C2ST는 자체 설정(튜닝된 XGB, 5-fold)이고 전체 데이터만 봄 | 논문 설정 C2ST를 전체 + class별(표본 수를 맞춰서)로 계산 |
| pairwise 지표는 SDMetrics Trend만 사용 | wNMIS와 pair별 기여도 |
| C2ST 구분 근거의 89%가 city/job (EXP-002) | 고카디널리티 컬럼 제외판을 함께 계산 |

---

## 2. 설정 한눈에 보기 (사전 고정)

### 2.1 논문 원형 확인

| 항목 | 내용 | 출처 |
|---|---|---|
| 코드 | `TabPC/` = GitHub `april-tools/tabpc` `main`. `src/metrics/metrics.py` · `src/util.py`가 2026-09-25에 받은 GitHub 본과 동일 | `diff` 확인 |
| NMI | NMI(x, y) = 2·I(x, y) / (H(x) + H(y)); 엔트로피 0이면 분모의 H를 1로 둠 | `src/util.py::df_mutual_information` |
| 이산화 | 수치형: **Real 기준 등간격 10개 구간** (`np.histogram_bin_edges`), Synthetic에 같은 경계. 고유값이 11개 이하면 이산화하지 않음. 범주형은 코드로 변환 | `df_common_binning`, `bin_dataframe` |
| **wNMIS** | 1 − Σ_{i<j} w_ij·\|NMI_R − NMI_S\| / Σ w_ij, w_ij = NMI_R + NMI_S | `MI_l1` (`nmi_l1_weighted_complement`) |
| NMIS | 1 − mean_{i<j} \|NMI_R − NMI_S\| (가중치 없음, 보조) | `nmi_l1_complement` |
| **XGB-C2ST** | SDMetrics `DetectionMetric`: `sdmetrics.utils.HyperTransformer` (문자열 컬럼 one-hot, 숫자 컬럼 평균 대치) → StratifiedKFold(3, shuffle) → SimpleImputer → RobustScaler → `XGBClassifier(eval_metric="logloss", enable_categorical=True, random_state=0)` (나머지 기본값). 보고값 AUC = mean_fold max(0.5, AUC_fold). Real/Synthetic를 따로 균형 맞추지 않음 | `XGBoostDetection`, sdmetrics 0.24.0 |

### 2.2 분석 목록

컬럼: 수치형 7 (`amt`, `lat`, `long`, `city_pop`, `merch_lat`, `merch_long`, `age`), 범주형 9 (`transaction_hour`, `transaction_weekday`, `transaction_month`, `category`, `gender`, `state`, `merchant`, `city`, `job`), target `is_fraud`. **HC** = 고카디널리티 `city` · `job` · `merchant` · `state`.

| ID | 지표 | 데이터 | 컬럼 | 역할 |
|---|---|---|---|---|
| W1 | wNMIS | 전체 Real 1,050,306 vs Synthetic 1,167,007 | 17 (target 포함) | **논문 정의 그대로** |
| W1-noHC | wNMIS | 〃 | 13 | 진단 |
| W2 | wNMIS | class별 · **matched n = 6,099** (Fraud: Real 전부 vs Synthetic 6,099 비복원 추출 / Normal: 양쪽 6,099 추출), 30회 반복. 구간 경계 = **전체 Real 기준** (W1과 동일) | 16 (`is_fraud` 제외) | **조건부 확장 (논문에 없는 지표)** |
| W2-noHC | wNMIS | W2와 같음 | 12 | 진단 |
| W2-classbin | wNMIS | W2와 같고, 구간 경계만 **해당 class Real 기준** | 16 | 민감도 |
| W2-floor | wNMIS | class별 **n = 3,049**: Real 대 Real(겹치지 않는 두 절반) vs Real 절반 대 Synthetic 3,049, 30회 | 16 | 표본 크기 noise floor (MI 추정 편향 확인) |
| C1 | XGB-C2ST | 전체 Real vs Synthetic (균형 맞추지 않음, 논문과 동일) | 17 | **논문 설정 그대로** |
| C1-noHC | XGB-C2ST | 〃 | 13 | 진단 |
| C2 | XGB-C2ST | class별 matched n = 6,099 (W2와 같은 추출 방식), 30회 | 16 | **조건부 확장** |
| C2-noHC | XGB-C2ST | 〃 | 12 | 진단 |

- W2 · C2의 30회 반복은 **같은 추출 인덱스를 공유**한다 (반복 r에서 wNMIS와 C2ST가 같은 표본을 씀).
- 반복 결과는 평균과 2.5 / 97.5 백분위(추출 변동)로 보고한다. 정식 CI가 아니다.
- C2ST는 fold별 **원래 AUC(0.5로 자르지 않은 값)**도 저장한다. 논문 보고값은 자른 값.
- wNMIS pair 기여도: contribution_ij = w_ij·\|ΔNMI_ij\| / Σw (합 = 1 − wNMIS). W1은 136쌍, W2는 120쌍 전부 저장.

### 2.3 비교와 해석 (사전 고정, 경계값은 정하지 않음)

- **Class 대비** (primary 비교): C2 Fraud AUC vs C2 Normal AUC, W2 Fraud wNMIS vs W2 Normal wNMIS. 30회 분포의 평균 차이와 백분위를 보고한다.
- **noise floor 보정**: W2-floor에서 class별로 (Real-Real wNMIS) − (Real-Syn wNMIS)를 계산한다. 이 값이 fraud에서 더 크면 "표본 크기 편향을 뺀 뒤에도 fraud의 dependency 차이가 크다"로 본다.
- **pair 기여도**: W1에서 (`amt`, `category`), (`amt`, `is_fraud`), (`category`, `is_fraud`)의 순위. W2에서 (`amt`, `category`) 기여도의 fraud / normal 비교.
- **C2ST 해석 틀**

| 패턴 | 해석 후보 |
|---|---|
| Fraud AUC가 높고 noHC에서도 높음 | 고카디널리티 컬럼만으로 설명되지 않는 fraud 쪽 차이 |
| noHC에서 0.5 가까이로 내려감 | Real/Synthetic 차이의 대부분이 city/job/merchant/state에서 옴 |
| Normal ≈ 0.5, Fraud만 높음 | EXP-003/004의 조건부 mismatch를 multivariate 지표도 지지 |

### 2.4 실행

- 스크립트: `scripts/evaluate_stronger_fidelity.py` (conda env `tabpc`, TabPC의 함수를 직접 import해서 사용)
- seed 42. C2ST fold 분할은 매 호출 전에 `np.random.seed`로 고정 (원래 SDMetrics는 seed 없음)
- CPU만 사용, XGBoost 스레드 8개

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-25 | 논문 · 코드 확인: arXiv 본문과 `TabPC/` 코드 대조, 로컬 `TabPC/` = GitHub `main` 확인 | — | — | ✅ |
| 2026-09-25 | 설계 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-25 | 스크립트 작성 · 검증 (scratchpad, 저장 안 함). 검증 중 프로토콜 조정 2건 (아래) | `evaluate_stronger_fidelity.py` | — | ✅ |
| 2026-09-25 | 본 실행 1차 (C1 전체 데이터) — **실패**: C1에서 프로세스가 OOM으로 강제 종료 (exit 137). 이 세션의 cgroup 메모리 한도가 64 GiB이고, SDMetrics 방식의 dense one-hot (약 220만 행 × 2,200열, float64 ≈ 39 GB + 복사본)이 이를 넘음. W1도 끝에 한꺼번에 저장하는 구조라 결과가 남지 않음 | 〃 | `…/stronger_metrics/run_attempt1_oom_killed.log` | ❌ |
| 2026-09-25 | 수정: **C1을 Real · Synthetic 각 200,000행 무작위 추출로 변경** (사전 고정에서 벗어남, §6), 이 추출에는 전체 Real로 fit한 one-hot vocabulary 사용 (C2와 동일). 단계마다 CSV를 저장하도록 변경. 20,000행 smoke run으로 동작 확인 | 〃 `--full-c2st-n` | — | ✅ |
| 2026-09-25 | 본 실행 2차 (C1만 빈 GPU 1번, 나머지 CPU), 약 8분 | 〃 (명령은 §8) | `results/fidelity/fraud_detection/stronger_metrics/` | ✅ |

**검증 내용**
- wNMIS: 5만 행 표본에서 이 스크립트 값 = TabPC 공식 `MI_l1()` 출력 (wNMIS 0.9540832825, NMIS 0.9894284429, 소수점 10자리까지 동일)
- C2ST: 옮겨 적은 fold 루프 = SDMetrics `XGBoostDetection.compute()` (같은 seed, 12컬럼 2만 대 2만 행: 0.5499279616 동일). 같은 seed로 두 번 돌리면 같은 값

**검증 중 조정한 것 (결과를 보기 전)**
1. SDMetrics는 RDT가 아닌 자체 `sdmetrics.utils.HyperTransformer`를 쓴다 (문자열 컬럼은 one-hot, 숫자 컬럼은 평균 대치). §2.1을 이에 맞게 고쳤다. 범주형 컬럼은 문자열로 바꿔서 넣는다 (정수형 hour/weekday/month도 범주로 처리되도록).
2. 이 one-hot은 처음 보는 범주에서 에러를 낸다. 6,099행 표본끼리 비교하면 Synthetic 표본에만 있는 범주가 생긴다 (예: `state` RI). 그래서 **C2(class별)는 one-hot vocabulary를 전체 Real에 한 번 fit하고 각 표본은 transform만 한다.** C1(전체)은 원래 프로토콜 그대로 (Real 입력에 fit). Synthetic의 범주는 모두 전체 Real 안에 있음을 확인했다 (state · city · job · merchant · category 모두 0개).
- 참고: `tabpc` env에는 sklearn이 없고, user site(`~/.local`)의 sklearn 1.7.2가 로드된다.

---

## 4. 결과

> 출처: `results/fidelity/fraud_detection/stronger_metrics/` — `wnmis_summary.csv`, `wnmis_floor_gap.csv`, `wnmis_pair_contributions.csv` (쌍별 평균), `wnmis_runs.csv` · `c2st_runs.csv` (반복별), `c2st_summary.csv`
> 방향: wNMIS ↑ (최대 1) · C2ST AUC → 0.5. 괄호는 30회 추출의 2.5 / 97.5 백분위 (정식 CI 아님).

### 4.1 전체 데이터 (논문 설정)

| ID | 지표 | 값 | 비교: EXP-002 |
|---|---|---:|---|
| W1 | wNMIS (17컬럼) | 0.944 | SDMetrics Overall 0.948 |
| W1-noHC | wNMIS (13컬럼) | 0.990 | |
| C1 | XGB-C2ST AUC (17컬럼, 각 200,000행 추출) | 0.633 | 자체 설정 C2ST 0.605 (전체 데이터, 5-fold) |
| C1-noHC | XGB-C2ST AUC (13컬럼) | 0.675 | |

### 4.2 Class별 (조건부 확장, matched n = 6,099, 30회)

| 지표 | Fraud | Normal | 차이 (Fraud − Normal) |
|---|---|---|---:|
| **C2 · XGB-C2ST AUC (16컬럼)** | **0.838** [0.831, 0.845] | 0.524 [0.511, 0.539] | +0.314 |
| **C2-noHC · XGB-C2ST AUC (12컬럼)** | **0.864** [0.857, 0.870] | 0.528 [0.513, 0.539] | +0.336 |
| W2 · wNMIS (16컬럼, 전체 Real 구간) | 0.925 [0.924, 0.927] | 0.973 [0.971, 0.975] | −0.048 |
| W2-classbin · wNMIS (class별 Real 구간) | 0.919 [0.918, 0.920] | 0.973 [0.971, 0.975] | −0.053 |
| W2-noHC · wNMIS (12컬럼) | 0.988 [0.985, 0.991] | 0.990 [0.984, 0.996] | −0.002 |
| W2-floor (n = 3,049): wNMIS Real-Real / Real-Syn | 0.996 / 0.939 | 0.996 / 0.979 | |
| **floor gap** = Real-Real − Real-Syn | **0.057** [0.054, 0.060] | 0.017 [0.014, 0.020] | +0.040 |

C2의 raw AUC(0.5로 자르지 않은 값) 평균은 논문 보고값과 같다 (Normal noHC만 0.52776 vs 0.52781).

### 4.3 wNMIS pair 기여도

| 분석 | 1 − wNMIS | 고카디널리티 쌍의 오차 비중 | 기여도 1위 | 그 다음 |
|---|---:|---:|---|---|
| W1 (전체) | 0.056 | 96% | `city`–`job` (NMI 0.934 → 0.756) | `state`–`job`, `state`–`city` |
| W2 Fraud | 0.075 | 97% | `city`–`job` (0.939 → 0.780) | **`transaction_month`–`city` (0.519 → 0.179)**, `state`–`job`, **`transaction_month`–`job` (0.438 → 0.116)** |
| W2 Normal | 0.027 | 94% | `city`–`job` (0.938 → 0.859) | `state`–`job`, `state`–`city` |
| W2-noHC Fraud | 0.012 | — | `long`–`merch_long` | `lat`–`merch_lat`, **`transaction_hour`–`category` (0.145 → 0.081)** |
| W2-noHC Normal | 0.010 | — | `lat`–`merch_lat` | `long`–`merch_long`, `transaction_hour`–`category` (0.156 → 0.148) |

**focus pair** (§2.3)

| 쌍 | W1 NMI Real / Syn (순위 / 136) | W2 Fraud (순위 / 120) | W2 Normal (순위 / 120) |
|---|---|---|---|
| `amt`–`category` | 0.0005 / 0.0006 (84위) | 0.0000 / 0.0050 (90위) | 0.0006 / 0.0010 (104위) |
| `amt`–`is_fraud` | 0.0001 / 0.0031 (55위) | — | — |
| `category`–`is_fraud` | 0.0016 / 0.0021 (62위) | — | — |

---

## 5. 관찰 · 해석

**관찰** (수치로 확인된 것)
1. **XGB-C2ST는 표본 수를 맞춰도 fraud를 훨씬 잘 구분한다.** Fraud 0.838 vs Normal 0.524. 30회 추출 범위가 겹치지 않는다.
2. **고카디널리티 컬럼을 빼도 Fraud AUC는 떨어지지 않는다** (0.864). Normal은 0.528로 여전히 0.5 근처다.
3. **wNMIS도 class 차이를 보인다.** Fraud 0.925 vs Normal 0.973. 표본 크기 noise floor를 빼도 차이가 남는다 (floor gap 0.057 vs 0.017). 그러나 이 차이는 거의 전부 고카디널리티 쌍에서 온다. 그 쌍들을 빼면 0.988 vs 0.990으로 차이가 사라진다.
4. **wNMIS는 amt 관련 구조를 보지 못한다.** `amt`–`category`의 NMI가 Real에서도 0.0005 (전체) · 0.0000 (Fraud)이다. `amt`는 1–27,390 범위에 꼬리가 길어 등간격 10구간에서 거의 모든 행이 첫 구간에 들어간다. EXP-003에서 크게 달랐던 구조가 wNMIS에는 나타나지 않는다.
5. **Fraud에만 있는 wNMIS 차이**: `transaction_month`–`city` (NMI 0.519 → 0.179), `transaction_month`–`job` (0.438 → 0.116). 정상에서는 상위에 없다. 고카디널리티를 뺀 경우 `transaction_hour`–`category`가 Fraud에서만 크게 약해졌다 (0.145 → 0.081, 정상은 0.156 → 0.148).
6. **예상과 다른 점**: 고카디널리티 컬럼을 빼면 C2ST AUC가 **오히려 올라갔다** (C1 0.633 → 0.675, C2 Fraud 0.838 → 0.864).
7. 전체 데이터의 headline 값은 EXP-002 지표와 비슷한 수준이다 (wNMIS 0.944 vs SDMetrics 0.948). 논문 설정 C2ST(0.633, 200,000행 추출)는 EXP-002 자체 설정(0.605)보다 약간 높다.

**해석** (추정 — 단정하지 않음)
- 관찰 1 · 2는 §2.3 해석 틀의 **"Normal ≈ 0.5, Fraud만 높음 + noHC에서도 높음"**에 해당한다. EXP-003/004에서 본 fraud 조건부 mismatch를 **multivariate 판별 지표도 독립적으로 지지**하고, 그 차이는 고카디널리티 컬럼만으로 설명되지 않는다.
- 반면 wNMIS의 class 차이는 대부분 지리 · 직업 · 시간 쌍에서 온다. 즉 **두 stronger metric이 서로 다른 것을 본다.** C2ST는 (amt를 포함한) 다변량 차이를, wNMIS는 이산화된 쌍별 의존성을 본다. wNMIS의 등간격 이산화는 꼬리가 긴 금액 변수에 둔감하다. "stronger" pairwise 지표도 task에 중요한 금액 구조를 놓칠 수 있다는 관찰이며, 논문 지표의 설계 한계가 이 데이터에서 드러난 사례로 본다.
- Fraud에서 `transaction_month`–`city` · `job` 의존이 크게 약해진 것은, Real의 fraud가 특정 카드(곧 특정 거주지 · 직업)에서 특정 기간에 몰려 일어나는 구조일 가능성과 맞는다 (Sparkov 시뮬레이터의 fraud episode). Synthetic은 이 시간 × 개인 군집 구조를 약하게 재현했을 수 있다. 확인하지 않았다.
- 관찰 6은 기본 설정 XGBoost(트리 100개)가 수천 개의 one-hot 열 때문에 다른 신호를 덜 활용했을 가능성이 있다. 확인하지 않았으며, "고카디널리티 컬럼이 판별을 돕지 않는다"는 뜻으로 해석하지 않는다.

---

## 6. 한계 · 이슈

- **class별 wNMIS · C2ST는 논문이 정의한 지표가 아니라 이 프로젝트의 조건부 확장이다.** 논문 수치와 직접 비교하지 않는다.
- plug-in MI는 표본이 작고 범주가 많을수록 위로 치우친다. HC 컬럼 쌍은 n = 6,099에서 NMI가 포화될 수 있다. 그래서 W2-floor와 W2-noHC를 같이 본다.
- `amt`처럼 꼬리가 긴 변수는 등간격 10개 구간에서 대부분이 첫 구간에 몰린다. 논문 정의를 따른 것이며, 금액 구조를 보는 데에는 EXP-003의 분위수 구간이 더 민감하다.
- **C1은 논문처럼 전체 데이터가 아니라 Real · Synthetic 각 200,000행 추출로 계산했다** (메모리 한도 64 GiB 때문, 사전 고정에서 벗어남). 1회만 계산한다. **C1의 XGBoost만 GPU(device=cuda)로 학습**했고 나머지는 CPU다. 장치가 다르면 결과가 아주 조금 다를 수 있다.
- EXP-003 ~ 006과 같은 한계: Sparkov 시뮬레이션 1개, TabDiff 1회 학습.

---

## 7. 다음 단계 (TODO)

- [ ] (선택) EXP-008 oracle repair
- [x] (선택) wNMIS를 분위수 구간으로 계산한 민감도 → §9 (2026-09-28)
- [x] XGB-C2ST 분해 (Zhang 2026) → §10 (2026-09-28)
- [ ] (선택) 같은 분해를 UCI Default의 TabPC · TabSyn · TabDiff에 적용 (Zhang의 default · TabDiff 수치와 대조)
- [x] 상태를 ✅로 바꾸고 `experiments/README.md`에 추가 (2026-09-26)

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 42 (반복 추출 · C2ST fold) |
| 결과 위치 | `results/fidelity/fraud_detection/stronger_metrics/` (로그 `run.log`) |
| 실행 명령 | `OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=1 /home/youngseok3/.conda/envs/tabpc/bin/python scripts/evaluate_stronger_fidelity.py --real-path TabDiff/data/fraud_detection/train.csv --synthetic-path data/synthetic/fraud_detection/tabdiff_final_1167007.csv --output-dir results/fidelity/fraud_detection/stronger_metrics --matched-n 6099 --floor-n 3049 --repeats 30 --seed 42 --full-c2st-device cuda --full-c2st-n 200000` |
| 환경 | conda env `tabpc` · torch 2.9.1 · torchmetrics 1.9.0 · xgboost 3.2.0 · sdmetrics 0.24.0 · rdt 1.22.0 · sdv 1.34.3 |

---

## 9. 후속 분석 A — wNMIS 구간 방식 민감도 (2026-09-28 추가)

> EXP-007 결과(§5 관찰 4: wNMIS가 `amt` 구조를 보지 못함)를 본 뒤 추가한 **사후 민감도 분석**이다. 본 결과(§4)는 논문 정의 그대로 보존하고 바꾸지 않는다.

### 9.1 질문

wNMIS가 `amt`–`category` 차이를 보지 못한 것은 **지표 자체의 한계**인가, **등간격 10구간이라는 이산화 방식** 때문인가?

### 9.2 설정 (사전 고정 — 새 구간의 결과를 보기 전에 확정)

| 설정 | 수치형 구간 | 역할 |
|---|---|---|
| EW10 | Real 기준 **등간격 10구간** | **Primary = §4 결과 그대로** (다시 계산해 동일함을 확인) |
| EW20 | Real 기준 등간격 20구간 | 민감도 A: "단순히 더 잘게 자르면 달라지는가" |
| **Q10** | Real 기준 **분위수 10구간** | **민감도 B (가장 중요)**: EXP-003의 분위수 사고방식 |
| Q20 | Real 기준 분위수 20구간 | 민감도 C |

- **모든 수치형 컬럼**에 같은 방식을 적용한다 (`amt`만 바꾸지 않는다). 범주형은 그대로.
- 분위수 경계가 겹치면(동점이 많은 컬럼) 중복 경계를 합친다 → 실제 구간 수가 줄 수 있으며, 컬럼별 실제 구간 수를 기록한다.
- 구간 경계 기준 데이터는 §2와 같다: W1 · W2 · W2-floor = 전체 Real, W2-classbin = 해당 class Real.
- 분석: W1 (전체), W2 (class별 matched n = 6,099, 30회), W2-floor (n = 3,049). **§4와 같은 seed · 같은 추출**을 쓴다. C2ST는 계산하지 않는다.
- 보고: 설정별 wNMIS, 그리고 **focus pair** (`amt`–`category`, `amt`–`is_fraud`, `category`–`is_fraud`)의 NMI_Real · NMI_Syn · 기여도 · 순위.
- 해석 틀 (경계값 없음):
  - Q10 · Q20에서 `amt`–`category`의 NMI_Real이 커지고 Real/Syn 차이와 기여도 순위가 크게 오름 → 관찰 4는 **이산화 방식 때문**
  - 분위수 구간에서도 여전히 작음 → pairwise NMI 지표 자체가 이 3-way 조건부 구조(EXP-003)를 잡기 어려움
- 이 분석은 논문 정의가 아니다 (EW10만 논문 정의).

### 9.3 한 일

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-28 | 설계 사전 고정 (§9.2) | — | — | ✅ |
| 2026-09-28 | 스크립트에 `--binning` · `--n-bins` · `--wnmis-only` 추가 (기본값 = 논문 정의). quantile smoke test는 에러 여부만 확인 | `evaluate_stronger_fidelity.py` | — | ✅ |
| 2026-09-28 | 본 실행 4개 설정 (약 8분, CPU). **EW10의 `wnmis_runs.csv`가 §4 원래 결과와 byte 단위로 동일** | `run_wnmis_binning_sensitivity_exp007.sh` | `results/fidelity/fraud_detection/stronger_metrics_binning/{ew10,ew20,q10,q20}/` | ✅ |

### 9.4 결과

> 출처: `results/fidelity/fraud_detection/stronger_metrics_binning/*/` — `wnmis_summary.csv`, `wnmis_floor_gap.csv`, `wnmis_pair_contributions.csv`, `run_metadata.json` (컬럼별 실제 구간 수: 모든 설정에서 줄어든 컬럼 없음)

**wNMIS 전체값**

| 설정 | W1 전체 | W2 Fraud | W2 Normal | floor gap Fraud / Normal |
|---|---:|---:|---:|---|
| EW10 (논문) | 0.944 | 0.925 | 0.973 | 0.057 / 0.017 |
| EW20 | 0.935 | 0.917 | 0.969 | 0.063 / 0.020 |
| Q10 | 0.933 | 0.913 | 0.968 | 0.066 / 0.021 |
| Q20 | 0.919 | 0.906 | 0.964 | 0.071 / 0.024 |

**`amt`–`category` (NMI Real / Syn, 기여도 비중, 순위)**

| 설정 | W1 전체 (136쌍) | **W2 Fraud (120쌍)** | W2 Normal (120쌍) |
|---|---|---|---|
| EW10 (논문) | 0.0005 / 0.0006 · 0.0% · 84위 | 0.0000 / 0.0050 · 0.0% · 90위 | 0.0006 / 0.0010 · 0.0% · 104위 |
| EW20 | 0.0014 / 0.0010 · 0.0% · 64위 | 0.0006 / 0.0107 · 0.0% · 85위 | 0.0019 / 0.0014 · 0.0% · 105위 |
| **Q10** | 0.128 / 0.114 · 0.2% · 27위 | **0.457 / 0.261 · 4.7% · 7위** | 0.132 / 0.117 · 0.3% · 27위 |
| Q20 | 0.122 / 0.107 · 0.2% · 31위 | 0.456 / 0.260 · 3.8% · 14위 | 0.130 / 0.113 · 0.3% · 31위 |

(기여도 비중 = 이 쌍의 기여도 / 전체 오차 1 − wNMIS)

다른 focus pair: `amt`–`is_fraud`는 모든 설정에서 NMI < 0.01. `category`–`is_fraud`는 범주형끼리라 구간 설정과 무관 (0.0016 / 0.0021).

### 9.5 관찰 · 해석

**관찰**
1. **등간격 구간은 더 잘게 나눠도(EW20) `amt`–`category` 의존을 보지 못한다** (NMI ≤ 0.002).
2. **분위수 구간(Q10)으로 바꾸면 Real에서 강한 의존이 드러난다.** Fraud에서 NMI 0.457 (Real) → 0.261 (Syn)으로 **약 43% 약해졌고**, 120쌍 중 7위의 오차 기여 쌍이 된다. Normal은 0.132 → 0.117 (약 12% 약해짐).
3. Q20도 Q10과 거의 같다 → 결과가 분위수 구간 수에 민감하지 않다.
4. 그래도 `amt`–`category`의 기여 비중은 Fraud W2에서 4.7%, 전체 W1에서 0.2%다. **wNMIS 전체값은 여전히 고카디널리티 쌍이 좌우한다.** 전체 wNMIS는 설정에 따라 0.919–0.944로 조금만 변한다.

**해석** (추정)
- §5 관찰 4("wNMIS가 amt 구조를 보지 못함")는 **지표 자체가 아니라 논문의 등간격 이산화 때문**이다. 분위수 이산화에서는 pairwise NMI도 EXP-003의 Fraud × Category × Amount 손상을 "fraud에서 의존이 약해짐"이라는 형태로 잡는다.
- 그러나 이 신호는 가중 평균인 wNMIS 하나의 값에는 거의 드러나지 않는다 (다른 쌍들에 묻힘). **pair 기여도를 함께 봐야** task에 중요한 구조 손상을 찾을 수 있다.
- 분위수 구간은 논문 정의가 아니다. 논문 수치와 비교할 때는 EW10을 쓴다.

---

## 10. 후속 분석 B — XGB-C2ST 분해 (Zhang 2026) (2026-09-28 추가)

> EXP-007 결과를 본 뒤 추가한 **사후 분석**이다. 본 결과(§4)는 바꾸지 않는다.

### 10.1 질문

§4.2에서 class별 C2ST는 Fraud 0.838 vs Normal 0.524였다. Fraud에서 Real/Synthetic을 구분하게 만든 것은 **열별 분포(marginal) 차이**인가, **열 사이 의존성**인가, 특히 **수치형–범주형 교차 관계**(예: `amt` × `category`, EXP-003)인가?

### 10.2 방법 출처

Jie Zhang, "Measuring the Dependency Gap: Diagnosing Inter-Column Fidelity in Tabular Generative Models", arXiv 2607.21636 (v5, 2026-08-25), §3. 공개 코드는 없다 (논문에 링크 없음).

| 성분 | 정의 (Zhang §3) |
|---|---|
| full | c2st(Real, Syn) |
| marg | c2st(Π(Real), Π(Syn)). Π = **열마다 독립적으로 행 순서를 섞음** (두 데이터 각각). 의존성은 모두 사라지고 marginal만 남는다 |
| **dep** | full − marg |
| cross (block) | c2st(Π_block(Real), Π_block(Syn)). Π_block = 수치형 묶음은 그대로 두고 **범주형 묶음 전체를 다른 행과 짝지음** → 묶음 안 의존성은 유지, 수치형–범주형 연결만 끊김 |
| **dep_cross** | full − cross |
| FF 기준 | c2st(Real, Π(Real)): Real의 의존성을 모두 없앴을 때 판별기가 얼마나 구분하는지 (의존성 신호의 최대 크기) |

### 10.3 설정 (사전 고정)

| 항목 | 내용 | Zhang과의 차이 |
|---|---|---|
| 판별기 · CV | **EXP-007 §2.1과 같은 C2ST** (SDMetrics 루프, 기본 XGBoost, 3-fold). 그래서 full은 §4.2의 C2 값과 같아야 한다 (재현 확인) | Zhang: XGBoost(설정 미기재), 5-fold, 동일 크기 다운샘플 |
| 데이터 | §4.2 C2와 **같은 추출** (matched n = 6,099, 30회), Fraud · Normal, 16컬럼 (target 제외) | Zhang: seed 5회 |
| 성분 계산 | **raw AUC(0.5로 자르지 않은 fold 평균)**로 계산한다. 0.5 근처인 marg · cross에서 자르기 편향이 차이값을 왜곡하지 않게 하기 위해서다. 자른 값도 함께 저장 | Zhang: c2st = max(AUC, 1 − AUC) |
| 순열 seed | `SeedSequence([42, 3, group, repeat])`, 추출 seed와 분리 | |
| Oracle | 계산하지 않는다 (Fraud는 Real 6,099행을 모두 쓰므로 새 Real 표본이 없음). 대신 FF 기준을 보고한다 | |
| 수치형 / 범주형 묶음 | 수치형 7 · 범주형 9 (§2.2) | |

- 보고: group별 full · marg · dep · cross · dep_cross · FF의 30회 평균과 2.5 / 97.5 백분위.
- 해석 틀 (경계값 없음):
  - Fraud의 dep가 크고 marg가 작음 → Fraud의 구분은 주로 **의존성 손상** 때문
  - dep_cross가 dep의 대부분 → 그 의존성 손상은 주로 **수치형–범주형 교차** (EXP-003의 `amt` × `category`와 같은 종류)
  - marg가 큼 → 열별 분포 차이만으로도 구분됨
- 결과는 C2ST 판별기 기준의 분해다. 인과 분해가 아니며, 성분이 합쳐서 정확히 full이 되는 것도 아니다 (marg와 cross는 서로 다른 순열 기준).

### 10.4 한 일

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-28 | 논문 확인 (arXiv 2607.21636 v5 §3), 설계 사전 고정 (§10.2–10.3) | — | — | ✅ |
| 2026-09-28 | 스크립트에 `--c2st-decomposition` 추가 (wNMIS · C1 · noHC 생략, 추출 순서 유지). 순열 함수 단위 검사 (열별 값 집합 보존 · 묶음 내부 의존 보존). smoke run (반복 1회)에서 **Fraud 반복 0의 full = §4.2 C2 값과 동일** 확인. 성분 값은 보지 않음 | `evaluate_stronger_fidelity.py` | — | ✅ |
| 2026-09-28 | 본 실행 (30회 × Fraud · Normal × 4 C2ST, CPU, 약 20분). **60개 추출 모두 full = §4.2 C2 값 (raw · paper 모두 동일)** | 〃 `--c2st-decomposition` | `results/fidelity/fraud_detection/stronger_metrics_c2st_decomposition/` | ✅ |

### 10.5 결과

> 출처: `results/fidelity/fraud_detection/stronger_metrics_c2st_decomposition/` — `c2st_decomposition_summary.csv`, `c2st_decomposition_runs.csv`, `c2st_runs.csv`. 값은 raw AUC 기준, 괄호는 30회의 2.5 / 97.5 백분위.

| 성분 | Fraud | Normal |
|---|---|---|
| full | 0.838 [0.831, 0.845] | 0.524 [0.511, 0.539] |
| marg (열마다 섞은 뒤) | **0.764** [0.757, 0.771] | 0.514 [0.502, 0.524] |
| **dep** = full − marg | **0.074** [0.066, 0.083] | 0.010 [−0.003, 0.021] |
| cross (범주형 묶음 재짝지음) | 0.789 [0.781, 0.797] | 0.518 [0.504, 0.533] |
| **dep_cross** = full − cross | **0.049** [0.041, 0.060] | 0.005 [−0.005, 0.015] |
| FF 기준 c2st(Real, Π Real) | 0.999 | 0.999 |

비율 (30회 중앙값): Fraud에서 dep / (full − 0.5) = 0.22, dep_cross / dep = 0.66. 참고: Zhang은 다른 데이터(adult · default)의 TabDiff에서 dep ≈ +0.055를 보고했다 (프로토콜이 달라 직접 비교는 하지 않는다).

### 10.6 관찰 · 해석

**관찰**
1. **Fraud 구분의 대부분은 열별 분포(marginal) 차이에서 온다.** 의존성을 모두 없애도 AUC가 0.764로 남는다. full − 0.5 = 0.338 중 marg − 0.5 = 0.264 (약 78%).
2. **그래도 의존성 손상도 분명히 있다.** Fraud dep = 0.074이고 30회 범위가 0을 넘는다. Normal dep는 0.010이며 범위가 0을 포함한다.
3. **Fraud 의존성 손상의 약 2/3는 수치형–범주형 교차에서 온다** (dep_cross 0.049 / dep 0.074).
4. **FF 기준은 0.999다.** 즉 판별기는 의존성이 완전히 사라지면 거의 완벽하게 알아챈다. Synthetic fraud의 의존성 손상(0.074)은 "완전 손실"에 비하면 작다.

**해석** (추정)
- 여기서 "marginal"은 **fraud 행 안에서의 열별 분포**, 즉 전체 데이터 기준으로는 `P(X | fraud)`다. 따라서 관찰 1은 "fraud의 class 조건부 분포 자체가 다르다"는 뜻이며, EXP-004의 Z 없는 기준선(`P(amt | fraud)` excess D 0.123)과 EXP-003의 `P(category | fraud)` TVD 0.144와 같은 방향이다. 전체 marginal 지표(KS 0.989)는 이 차이를 보지 못한다.
- 그 위에 더해지는 의존성 손상의 주된 종류가 수치형–범주형 교차라는 점(관찰 3)은 EXP-003 · 004의 `amt` × `category` 손상, §9의 분위수 NMI 결과(Fraud에서 `amt`–`category` NMI 43% 약해짐)와 일관된다. 다만 C2ST 분해는 어떤 쌍인지까지는 알려 주지 않는다.
- 성분은 서로 다른 순열 기준에서 계산한 AUC 차이라 합이 정확히 full이 되지 않는다. 인과적 분해가 아니다.
- Normal은 모든 성분이 0.5 근처라, 차이가 fraud에 집중된다는 §4.2 결론과 같다.
