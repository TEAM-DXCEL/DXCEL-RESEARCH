# EXP-012 · default_credit — 생성 모델 3개의 C2ST 분해 · 열별 원인 (UCI Default: TabPC · TabSyn · TabDiff)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-28 ~ (진행 중) |
| **상태** | 🟡 진행 중 |
| **데이터셋** | UCI Default — Real Train 24,300 (연체 5,375) vs 각 생성 모델 Synthetic 24,300 (연체 TabPC 5,370 · TabSyn 5,399 · TabDiff 4,937) |
| **생성 모델** | 새로 학습하지 않음 — TabPC (EXP-008), TabSyn · TabDiff (팀원 결과, `김영석/checklist/DEFAULT_CREDIT_EXPERIMENT_CHECKLIST.md`) |
| **평가 모델** | XGBoost C2ST (EXP-007 · 010과 같은 논문 설정) |
| **평가 축** | Fidelity (global, class별, 성분 · 열 단위 분해) |
| **한 줄 결론** | 같은 UCI 데이터에서도 **모델마다 분해 양상이 크게 다르다 → 양상 차이는 주로 모델 쪽 특성.** TabPC는 의존성 손상이 크고(dep 0.25–0.26) 그 2/3가 수치형–범주형 교차, TabSyn은 중간(dep 0.11–0.12)이며 거의 전부 같은 형식 안(`BILL_AMT` 월별), TabDiff는 작다(dep 0.04–0.06, Zhang의 default · TabDiff 0.055와 비슷한 크기). 세 모델 모두 `PAY_0`는 주된 원인 열이 아니다 |

---

## 1. 왜 했나

C2ST 분해(Zhang 2026)를 두 조합에 적용한 결과가 정반대였다.
- Sparkov + TabDiff (EXP-007 §10): Fraud 구분의 약 78%가 **열별 분포(marg)** 차이, dep 0.074
- UCI + TabPC (EXP-010 §10): 구분의 대부분이 **의존성(dep ≈ 0.26)**, marg는 작음

데이터와 모델이 둘 다 달라서, 이 차이가 **데이터 때문인지 모델 때문인지** 가를 수 없었다. 또 의존성 손상의 2/3가 수치형–범주형 교차라는 것까지는 알지만, **어느 열이 원인인지**는 몰랐다.

> 질문 1: 같은 UCI 데이터에서 TabSyn · TabDiff도 TabPC처럼 의존성 위주로 구분되는가?
> 질문 2: 각 모델에서 C2ST 차이를 만드는 열은 무엇인가?

---

## 2. 설정 (사전 고정)

### 2.1 데이터

| 비교 대상 | 파일 | 연체 행 |
|---|---|---:|
| Real Train | `data/processed/default_credit/train.csv` | 5,375 |
| TabPC | `data/synthetic/default_credit/tabpc_main_best_24300.csv` | 5,370 |
| TabSyn | `data/synthetic/default_credit/tabsyn_main_24300.csv` | 5,399 |
| TabDiff | `data/synthetic/default_credit/tabdiff_main_24300.csv` | 4,937 |

- 세 Synthetic 모두 컬럼 순서가 Real과 같고, Real에 없는 범주가 없다 (확인함). 수치형은 Synthetic에서 float, Real에서 int이다 (EXP-010과 같음).
- 컬럼: 수치형 14 · 범주형 9 · target 제외 (EXP-010과 같음).

### 2.2 분석

| 항목 | 내용 |
|---|---|
| 표본 수 | **세 모델 공통 matched n = 4,937** (가장 적은 TabDiff 연체 수). class별 30회 추출. 모델마다 Synthetic 행 수가 달라 추출 인덱스는 모델마다 다르다 |
| 판별기 | EXP-007 · 010과 같은 C2ST (SDMetrics 루프, 기본 XGBoost, 3-fold), 성분은 raw AUC로 계산 |
| **A. 성분 분해** (질문 1) | full · marg · dep = full − marg · cross · dep_cross = full − cross · FF (EXP-007 §10.2, Zhang §3) |
| **B. 열별 원인** (질문 2) | 열 c 하나만 행 순서를 섞은 C2ST: perm_c = c2st(Π_c Real, Π_c Syn). **dep_c = full − perm_c** = 구분력 중 "열 c와 다른 열의 관계"에 기대는 부분 (c의 marginal은 그대로). 23개 열 전부 |
| seed | 추출 42 · 성분 순열 `SeedSequence([42, 3, target, repeat])` · 열별 순열 `SeedSequence([42, 4, target, repeat, 열 번호])` |

- 참고: TabPC는 EXP-010(n = 5,370)과 표본 수가 달라 값이 조금 다를 수 있다. EXP-010 값은 참고로 둔다.

### 2.3 해석 틀 (경계값 없음)

**질문 1**

| 패턴 | 해석 후보 |
|---|---|
| TabSyn · TabDiff도 dep가 크고 marg가 작음 | UCI + TabPC의 "의존성 위주" 양상은 **데이터(UCI) 쪽 특성** |
| TabDiff는 marg가 크고 dep가 작음 (Sparkov와 비슷) | 양상 차이는 **모델 쪽 특성** |
| 모델마다 다름 | 모델별 특성, 한 가지로 정리하지 않음 |

**질문 2**
- 모델 · class별로 dep_c 순위를 보고한다. 사전 관심 열: `PAY_0` (EXP-009 D2), `LIMIT_BAL`, `BILL_AMT1`–`6` (EXP-010 wNMIS 상위).
- dep_c는 서로 겹치므로 더하면 dep와 같지 않다. 비슷한 정보를 가진 열이 여럿이면(예: 월별 `BILL_AMT`) 한 열만 섞어도 다른 열이 대신 신호를 주어 dep_c가 작게 나올 수 있다 (가림 효과).

### 2.4 참고 비교

Zhang (arXiv 2607.21636 v5)은 "default" 데이터의 TabDiff에서 dep ≈ +0.055를 보고했다. 프로토콜이 달라 직접 비교하지 않고 나란히만 적는다.

### 2.5 실행

- `evaluate_stronger_fidelity.py`에 `--column-attribution` 추가 (기본 동작 불변)
- `scripts/run_exp012_uci_generators.sh`: 세 모델을 병렬 실행, CPU만 사용

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-28 | 입력 확인 (행 수 · 컬럼 순서 · 범주 · dtype), 설계 사전 고정 (§2) | — | — | ✅ |
| 2026-09-28 | `--column-attribution` 추가. 검증: EXP-010 설정(n = 5,370, 반복 1회)으로 돌렸을 때 연체 반복 0의 full · marg · cross · FF가 EXP-010 §10 값과 동일. smoke run (TabDiff, 반복 1회)은 에러 여부와 출력 행 수(23열 × 2 class)만 확인 | `evaluate_stronger_fidelity.py` | — | ✅ |
| 2026-09-28 | 본 실행: 3개 모델 병렬 (각 30회 × 2 class × 27 C2ST, CPU, 약 20분) | `run_exp012_uci_generators.sh` | `results/fidelity/default_credit/c2st_decomposition_generators/` | ✅ |

---

## 4. 결과

> 출처: `results/fidelity/default_credit/c2st_decomposition_generators/{tabpc,tabsyn,tabdiff}/` — `c2st_decomposition_summary.csv`, `c2st_decomposition_runs.csv`, `column_attribution_summary.csv`, `column_attribution_runs.csv`. raw AUC 기준, matched n = 4,937, 괄호는 30회 2.5 / 97.5 백분위. 연체 = 스크립트의 `fraud`.

### 4.1 성분 분해 (질문 1)

| 모델 | class | full | marg | **dep** | **dep_cross** | marg 비중 ¹ | dep_cross / dep ¹ |
|---|---|---|---|---|---|---:|---:|
| **TabPC** | 연체 | 0.847 [0.841, 0.853] | 0.587 [0.573, 0.600] | **0.260** [0.249, 0.278] | **0.175** [0.167, 0.186] | 0.25 | 0.68 |
| | 비연체 | 0.765 [0.757, 0.773] | 0.514 [0.502, 0.528] | **0.251** [0.234, 0.265] | **0.169** [0.156, 0.182] | 0.05 | 0.66 |
| **TabSyn** | 연체 | 0.661 [0.654, 0.671] | 0.544 [0.535, 0.557] | **0.117** [0.102, 0.130] | 0.011 [−0.002, 0.025] | 0.27 | 0.10 |
| | 비연체 | 0.653 [0.642, 0.663] | 0.545 [0.529, 0.558] | **0.108** [0.092, 0.123] | 0.008 [−0.003, 0.016] | 0.30 | 0.08 |
| **TabDiff** | 연체 | 0.588 [0.579, 0.598] | 0.546 [0.534, 0.554] | **0.042** [0.029, 0.053] | 0.001 [−0.013, 0.013] | 0.53 | 0.02 |
| | 비연체 | 0.590 [0.577, 0.598] | 0.531 [0.516, 0.550] | **0.059** [0.041, 0.073] | 0.005 [−0.006, 0.018] | 0.33 | 0.08 |

¹ 30회 중앙값. marg 비중 = (marg − 0.5) / (full − 0.5). FF 기준은 세 모델 · 두 class 모두 1.000.
TabPC의 값은 EXP-010 §10.4 (n = 5,370: 연체 dep 0.263 · 비연체 0.258)와 거의 같다.

**참고 (다른 조건)**: Sparkov + TabDiff Fraud (EXP-007 §10.5): full 0.838 · marg 0.764 · dep 0.074 · dep_cross 0.049. Zhang (default · TabDiff): dep ≈ +0.055.

### 4.2 열별 원인 (질문 2): dep_c 상위 (30회 평균 [2.5, 97.5])

| 모델 | class | 1위 | 2위 | 3위 | `PAY_0` | `LIMIT_BAL` |
|---|---|---|---|---|---|---|
| TabPC | 연체 | `PAY_AMT1` 0.042 [0.034, 0.052] | `PAY_AMT2` 0.033 | `BILL_AMT1` 0.021 | 0.010 (9위) | 0.008 (13위) |
| | 비연체 | `PAY_AMT1` 0.038 [0.031, 0.046] | `PAY_AMT2` 0.033 | `PAY_3` 0.030 | 0.011 (12위) | 0.009 (15위) |
| TabSyn | 연체 | `BILL_AMT3` 0.021 [0.010, 0.033] | `BILL_AMT6` 0.020 | `BILL_AMT1` 0.019 | 0.003 (17위) | 0.012 (10위) |
| | 비연체 | `BILL_AMT2` 0.022 [0.013, 0.035] | `BILL_AMT3` 0.020 | `BILL_AMT6` 0.020 | 0.002 (19위) | 0.009 (12위) |
| TabDiff | 연체 | `LIMIT_BAL` 0.016 [0.005, 0.029] | `BILL_AMT1` 0.008 (범위 0 포함) | `BILL_AMT6` 0.008 (0 포함) | 0.001 (17위) | **1위** |
| | 비연체 | `LIMIT_BAL` 0.015 [0.000, 0.027] | `BILL_AMT6` 0.014 | `BILL_AMT2` 0.012 | 0.002 (17위) | **1위** |

TabPC의 4–6위: 연체 `PAY_3` · `PAY_2` · `PAY_AMT3`, 비연체 `BILL_AMT1` · `PAY_AMT3` · `PAY_4`. TabSyn의 상위 6개는 거의 모두 `BILL_AMT` 월별 (비연체 5–6위만 `PAY_AMT2` · `PAY_AMT1`). 전체 표는 `column_attribution_summary.csv`.

---

## 5. 관찰 · 해석

**관찰**
1. **같은 데이터에서도 모델마다 C2ST 차이의 크기와 구성이 다르다.**
   - TabPC: 구분이 가장 쉽고(full 0.77–0.85) 대부분이 의존성(dep 0.25–0.26), 그중 2/3가 수치형–범주형 교차
   - TabSyn: 중간 (full 0.65–0.66, dep 0.11–0.12). 교차는 거의 0 → 의존성 손상이 **같은 형식 안**(수치형끼리 또는 범주형끼리)에 있다
   - TabDiff: 가장 어렵다 (full 0.59, dep 0.04–0.06). 교차는 0 근처
2. **TabDiff의 dep(0.04–0.06)는 Zhang이 default · TabDiff에서 보고한 0.055와 비슷한 크기**이고, Sparkov + TabDiff Fraud의 0.074와도 비슷하다. 프로토콜이 달라 직접 비교는 아니다.
3. **UCI에서는 세 모델 모두 연체와 비연체의 분해 값이 비슷하다.** Sparkov + TabDiff처럼 차이가 target class 하나에 몰리지 않는다.
4. **열별 원인은 모델마다 다르다.**
   - TabPC: `PAY_AMT1` · `PAY_AMT2`(상환액)와 `PAY_2` · `PAY_3`(과거 상환 상태)가 상위 → 상환액과 상환 상태 사이 관계일 가능성
   - TabSyn: 월별 `BILL_AMT` → 청구액의 월 간 관계 (EXP-010에서 wNMIS 상위였던 쌍과 같은 종류)
   - TabDiff: `LIMIT_BAL`만 뚜렷하고 나머지는 범위가 0을 포함
5. **세 모델 모두 `PAY_0`는 주된 원인 열이 아니다** (9–19위, dep_c ≤ 0.011).
6. 가장 큰 dep_c(TabPC `PAY_AMT1` 0.042)도 전체 dep(0.26)의 약 1/6이다. 의존성 손상이 여러 열에 흩어져 있거나, 비슷한 열이 서로를 가리는 효과가 있다.

**해석** (추정)
- 질문 1: §2.3 틀로 보면 **"모델마다 다름"**이다. UCI + TabPC의 "의존성 위주" 양상은 UCI 데이터 특성이 아니라 **TabPC 쪽 특성**에 가깝다. 반대로 TabDiff는 두 데이터셋 모두에서 dep가 0.04–0.07로 작다. Sparkov에서 TabDiff의 fraud 구분이 marginal 위주였던 것도 TabDiff 쪽 경향과 맞는다 (다만 Sparkov의 fraud 집중은 희소 class · 과대 생성의 영향일 수 있어 데이터 효과를 배제하지 않는다).
- TabPC의 수치형–범주형 교차 손상은 상환액(`PAY_AMT`)과 상환 상태(`PAY_k`) 사이 관계에서 올 가능성이 있다. TabPC가 열 관계를 트리 하나(chow-liu tree)로 근사해서 여러 월에 걸친 상환 구조를 담기 어렵다는 가설과 맞지만, 모델 내부는 확인하지 않았다.
- EXP-009에서 재현된 `LIMIT_BAL × PAY_0` 조건부 차이는 C2ST 차이의 주된 원인이 아니다 (`PAY_0` dep_c가 작음). 조건부 분포 차이가 **실재하지만 전체 판별력에는 작은 몫**이라는 뜻으로 본다. 다만 dep_c는 가림 효과가 있어 단정하지 않는다.
- 평가 관점: 세 모델의 marginal 지표(KS 0.985–0.992)는 비슷하지만, C2ST와 그 분해는 모델마다 **다른 종류의 구조 손상**을 보여 준다. 하나의 fidelity 점수로 모델을 비교하면 이 차이를 놓친다.

---

## 6. 한계 · 이슈

- class별 C2ST와 분해는 논문 정의가 아니라 이 프로젝트의 확장이다 (EXP-007 · 010과 같음).
- TabSyn · TabDiff는 팀원이 생성했다. 생성 설정과 이력은 체크리스트 문서를 따른다 (TabSyn은 VAE checkpoint 선택에 Validation 사용, TabDiff는 공식 test-mode 진단 실패 후 저장된 CSV를 hash 검증해 사용).
- 각 모델 생성 1회.
- dep_c는 열 사이 가림 효과가 있어 "이 열이 원인이 아니다"의 증거로 쓰지 않는다.

---

## 7. 다음 단계 (TODO)

- [ ] (선택) TabPC 상위 열(`PAY_AMT1`, `PAY_3`) 쌍 단위 확인
- [ ] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md`에 추가

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | §2.2 |
| 결과 위치 | `results/fidelity/default_credit/c2st_decomposition_generators/{tabpc,tabsyn,tabdiff}/` |
| 환경 | conda env `tabpc` (EXP-007과 동일) |
