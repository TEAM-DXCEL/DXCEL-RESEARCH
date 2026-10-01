# EXP-010 · default_credit — class별 XGB-C2ST · wNMIS (UCI Default + TabPC)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-26 ~ (진행 중) |
| **상태** | 🟡 진행 중 |
| **데이터셋** | EXP-008 · 009와 동일 — Real Train 24,300 (연체 5,375) vs TabPC Synthetic 24,300 (연체 5,370) |
| **생성 모델** | 새로 학습하지 않음 — EXP-008의 TabPC 합성 데이터를 재사용 |
| **평가 모델** | XGBoost (C2ST, 논문 설정 — EXP-007과 동일) |
| **평가 축** | Fidelity (global, 전체와 class별) |
| **한 줄 결론** | **두 class 모두 Real/Synthetic이 잘 구분된다** (표본 수 맞춤 C2ST: 연체 0.851 · 비연체 0.772). Sparkov + TabDiff(Fraud 0.838 · Normal 0.524)와 달리 차이가 연체 class에만 몰려 있지 않다. 전체 데이터 C2ST는 0.867, wNMIS는 0.988로 여전히 높다 |

---

## 1. 왜 했나

EXP-007(Sparkov + TabDiff)에서 표본 수를 맞춘 class별 XGB-C2ST는 Fraud 0.838 vs Normal 0.524로, 조건부 mismatch가 fraud에 몰려 있음을 multivariate 수준에서 보였다. EXP-009에서는 UCI + TabPC에서도 연체 조건부 mismatch가 재현됐지만, 비연체 쪽에도 PAY_0 조건부 차이가 있었다. EXP-008의 전체 C2ST는 0.825로 높았다.

> 질문: UCI + TabPC에서 C2ST가 Real/Synthetic을 잘 구분하는 것은 **연체 class에 몰린 차이**인가, **두 class 모두의 차이**인가?

---

## 2. 설정 한눈에 보기 (사전 고정)

### 2.1 데이터 · 컬럼

| 항목 | 내용 |
|---|---|
| Real / Synthetic | `data/processed/default_credit/train.csv` / `data/synthetic/default_credit/tabpc_main_best_24300.csv` |
| 수치형 (14) | `LIMIT_BAL`, `AGE`, `BILL_AMT1`–`6`, `PAY_AMT1`–`6` |
| 범주형 (9) | `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_0`, `PAY_2`–`PAY_6` |
| Target | `default payment next month` |

### 2.2 분석 (EXP-007과 같은 스크립트 · 프로토콜)

| ID | 지표 | 데이터 | 역할 |
|---|---|---|---|
| C1 | XGB-C2ST (논문 설정) | 전체 Real 24,300 vs Synthetic 24,300, 24컬럼 (target 포함) | 논문 설정 그대로 (EXP-007과 달리 **전체 데이터**, 추출 없음) |
| **C2** | XGB-C2ST | class별 **matched n = 5,370**, 23컬럼 (target 제외), 30회. 연체: Real 5,375 중 5,370 추출 vs Synthetic 전부 / 비연체: 양쪽 5,370 추출 | **primary (조건부 확장)** |
| W1 | wNMIS | 전체, 24컬럼 | 논문 정의 (보조) |
| W2 · W2-classbin · W2-floor | wNMIS | C2와 같은 추출, floor는 n = 2,685 (Real-Real vs Real-Syn) | 보조 |

- UCI에는 고카디널리티 컬럼이 없으므로 **noHC 판은 계산하지 않는다**.
- C2의 one-hot vocabulary는 EXP-007과 같이 전체 Real에 한 번 fit한다. C1은 Real 입력에 fit한다 (논문 프로토콜).

### 2.3 비교 · 해석 (사전 고정, 경계값 없음)

- **Primary 비교**: C2 연체 AUC vs C2 비연체 AUC (30회 평균과 2.5 / 97.5 백분위).
- 해석 틀:

| 패턴 | 해석 후보 |
|---|---|
| 비연체 ≈ 0.5, 연체만 높음 | 차이가 연체 class에 몰림 (EXP-007과 같은 양상) |
| 두 class 모두 높음 | class와 관계없는 전반적 차이 (EXP-009 관찰 4와 일관) |
| 두 class 모두 0.5 근처인데 C1이 높음 | 차이가 class 경계 자체(target과의 결합)에 있음 |

- EXP-008의 C2ST(0.825)는 EXP-002 계열 설정(XGB 300 trees, 5-fold)이라 C1과 직접 같지 않다. 둘을 나란히 보고한다.

### 2.4 실행

- `scripts/evaluate_stronger_fidelity.py`를 컬럼 목록을 인자로 받도록 일반화 (기본값 = EXP-007 컬럼, EXP-007 동작은 그대로)
- seed 42, conda env `tabpc`, CPU

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-26 | 설계 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-26 | 스크립트 일반화: 컬럼 목록 · target · 고카디널리티 목록 · focus pair를 인자로 받음. 고카디널리티 목록이 비면 noHC 분석을 건너뜀. **Sparkov 기본값의 smoke 출력(wnmis_runs · c2st_runs · pair 기여도)이 일반화 전과 byte 단위로 동일** | `evaluate_stronger_fidelity.py` | — | ✅ |
| 2026-09-26 | 본 실행 (CPU, 수 분) | 〃 (명령은 §8) | `results/fidelity/default_credit/stronger_metrics/` | ✅ |

---

## 4. 결과

> 출처: `results/fidelity/default_credit/stronger_metrics/` — `c2st_summary.csv`, `c2st_runs.csv`, `wnmis_summary.csv`, `wnmis_floor_gap.csv`, `wnmis_pair_contributions.csv`
> 괄호는 30회 추출의 2.5 / 97.5 백분위 (정식 CI 아님). 연체 = 스크립트의 `fraud`, 비연체 = `normal`.

### 4.1 XGB-C2ST (논문 설정)

| ID | 데이터 | AUC | 비교: Sparkov + TabDiff (EXP-007) |
|---|---|---:|---:|
| C1 | 전체 24,300 vs 24,300 (24컬럼) | **0.867** (fold 0.864–0.869) | 0.633 (200,000행 추출) |
| **C2 연체** | matched n = 5,370 (23컬럼) | **0.851** [0.845, 0.857] | Fraud 0.838 |
| **C2 비연체** | 〃 | **0.772** [0.759, 0.784] | Normal 0.524 |
| 차이 (연체 − 비연체) | | +0.080 | +0.314 |

EXP-008 (자체 설정 XGB 300 trees, 5-fold): 0.825 (target 포함).

### 4.2 wNMIS

| 분석 | 연체 | 비연체 |
|---|---:|---:|
| W1 전체 (24컬럼) | 0.988 (EXP-008과 동일 값) | |
| W2 (matched n, 전체 Real 구간) | 0.970 [0.969, 0.970] | 0.986 [0.981, 0.990] |
| W2-classbin | 0.965 | 0.986 |
| floor gap (n = 2,685, Real-Real − Real-Syn) | 0.019 [0.012, 0.025] | 0.003 [−0.000, 0.008] |

**pair 기여도**: W1 · W2 모두 기여도 상위는 `BILL_AMT` 월별 쌍이다 (예: W1 `BILL_AMT4`–`BILL_AMT5` NMI 0.527 → 0.487, W2 연체 `BILL_AMT2`–`BILL_AMT4` 0.565 → 0.486). focus pair `LIMIT_BAL`–`PAY_0`는 NMI 0.037 → 0.013으로 약해졌지만 값 자체가 작아 기여도 순위는 51 / 276 (W1)이다. `PAY_0`–target은 0.078 → 0.081로 보존됐다.

---

## 5. 관찰 · 해석

**관찰**
1. **표본 수를 맞춰도 두 class 모두 C2ST가 0.5에서 멀다** (연체 0.851, 비연체 0.772). 연체가 0.08 더 높다.
2. Sparkov + TabDiff는 Normal이 0.524로 거의 구분되지 않았다. UCI + TabPC는 비연체도 0.772로 잘 구분된다.
3. wNMIS는 전체 0.988로 높고, class별로도 0.97 이상이다. 차이는 주로 `BILL_AMT` 월별 의존성에서 온다.
4. `LIMIT_BAL`–`PAY_0` 의존(NMI)은 Real의 약 1/3로 약해졌다 (0.037 → 0.013). 절대값이 작아 wNMIS에는 거의 반영되지 않는다.

**해석** (추정)
- §2.3 해석 틀로는 **"두 class 모두 높음"**에 가깝다. 즉 UCI + TabPC의 Real/Synthetic 차이는 연체 class에 몰린 것이 아니라 전반적이고, 연체 쪽이 조금 더 크다. EXP-009의 관찰 4 (비연체에도 PAY_0 조건부 차이)와 같은 방향이다.
- 따라서 "높은 marginal · pairwise fidelity 뒤에 multivariate 차이가 숨는다"는 두 데이터 · 모델 조합 모두에서 관찰됐지만, **그 차이가 target 조건부로 몰리는 정도는 조합마다 다르다** (Sparkov + TabDiff: fraud에 집중 / UCI + TabPC: 전반적).
- `BILL_AMT` 월별 의존성과 C2ST 차이의 관계는 확인하지 않았다 (feature importance 미계산).

---

## 6. 한계 · 이슈

- class별 C2ST · wNMIS는 논문이 정의한 지표가 아니라 이 프로젝트의 조건부 확장이다 (EXP-007과 같음).
- 연체 C2 반복은 Real에서 5행만 빠지므로 30회가 거의 같은 데이터다. 반복 간 변동은 주로 fold 분할 차이다.
- 생성 1회 (EXP-008).

---

## 7. 다음 단계 (TODO)

- [x] EXP-011: UCI Utility linkage (2026-09-26)
- [ ] (선택) C2ST feature importance
- [ ] TabSyn · TabDiff에 같은 분해 + 열별 원인 찾기 → **EXP-012**
- [ ] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md`에 추가

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 42 |
| 결과 위치 | `results/fidelity/default_credit/stronger_metrics/` (로그 `run.log`) |
| 실행 명령 | `OMP_NUM_THREADS=8 /home/youngseok3/.conda/envs/tabpc/bin/python scripts/evaluate_stronger_fidelity.py --real-path data/processed/default_credit/train.csv --synthetic-path data/synthetic/default_credit/tabpc_main_best_24300.csv --output-dir results/fidelity/default_credit/stronger_metrics --numerical LIMIT_BAL AGE BILL_AMT1 … PAY_AMT6 --categorical SEX EDUCATION MARRIAGE PAY_0 PAY_2 … PAY_6 --target "default payment next month" --high-cardinality --focus-pairs … --matched-n 5370 --floor-n 2685 --repeats 30 --seed 42` (전체 인자는 `run_metadata.json`) |
| 환경 | conda env `tabpc` (EXP-007과 동일) |

---

## 9. 후속 분석 A — wNMIS 구간 방식 민감도 (2026-09-28 추가)

> EXP-007 §9와 같은 분석을 UCI + TabPC에 적용한다. EXP-010 결과를 본 뒤 추가한 **사후 분석**이며, 본 결과(§4)는 바꾸지 않는다.

### 9.1 설정 (사전 고정 — EXP-007 §9.2와 같음)

| 설정 | 수치형 구간 | 역할 |
|---|---|---|
| EW10 | Real 등간격 10구간 | Primary = §4 결과 그대로 (다시 계산해 `wnmis_runs.csv`가 byte 단위로 같은지 확인) |
| EW20 | Real 등간격 20구간 | 민감도 A |
| **Q10** | Real 분위수 10구간 | **민감도 B (가장 중요)** |
| Q20 | Real 분위수 20구간 | 민감도 C |

- 14개 수치형 컬럼 모두에 적용. 분위수 경계가 겹치면 합친다. Real 기준 사전 확인: `LIMIT_BAL` Q20 → 18구간, `PAY_AMT1` Q10 → 9구간 · Q20 → 17구간, `PAY_AMT6` Q10 → 8구간 (0이 많음). 실제 구간 수는 `run_metadata.json`에 기록.
- §4와 같은 seed · 같은 추출 (matched n = 5,370, floor n = 2,685, 30회). C2ST는 계산하지 않는다.
- focus pair: `LIMIT_BAL`–`PAY_0` (EXP-009 D2), `LIMIT_BAL`–target, `PAY_0`–target.
- 해석 틀 (경계값 없음): Q10 · Q20에서 `LIMIT_BAL`–`PAY_0`의 Real/Syn NMI 차이와 기여 순위가 크게 오르면 → 등간격 이산화가 이 구조를 가리고 있었음. 여전히 작으면 → pairwise NMI로는 EXP-009의 조건부 차이가 잘 보이지 않음.

### 9.2 한 일

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-28 | 설계 사전 고정 (§9.1) | — | — | ✅ |
| 2026-09-28 | 본 실행 4개 설정 (CPU). `run_exp010_followups.sh`로 순차 시작 → EW10 완료 후 **분해(§10)를 병렬로 돌리기 위해 드라이버만 중단** (진행 중이던 EW20 프로세스는 끝까지 실행). Q10 · Q20 · EW10 재현 확인은 같은 인자로 이어서 실행. 결정적 계산이라 순차 실행과 결과가 같다. **EW10의 `wnmis_runs.csv`가 §4 원래 결과와 byte 단위로 동일** | `run_exp010_followups.sh` (+ 같은 인자의 개별 실행) | `results/fidelity/default_credit/stronger_metrics_binning/{ew10,ew20,q10,q20}/` | ✅ |


### 9.3 결과

> 출처: `results/fidelity/default_credit/stronger_metrics_binning/*/` — `wnmis_summary.csv`, `wnmis_floor_gap.csv`, `wnmis_pair_contributions.csv`, `run_metadata.json`. 연체 = 스크립트의 `fraud`.
> 실제 구간 수가 줄어든 컬럼: Q10 `PAY_AMT1`–`2` 9, `PAY_AMT3`–`6` 8 · Q20 `LIMIT_BAL` 18, `BILL_AMT2`–`6` 18–19, `PAY_AMT1`–`6` 16–17 (0 · 동점이 많음). 등간격 설정은 줄어든 컬럼 없음.

**wNMIS 전체값**

| 설정 | W1 전체 | W2 연체 | W2 비연체 | floor gap 연체 / 비연체 |
|---|---:|---:|---:|---|
| EW10 (논문) | 0.988 | 0.970 | 0.986 | 0.019 / 0.003 |
| EW20 | 0.986 | 0.967 | 0.985 | 0.023 / 0.005 |
| Q10 | 0.984 | 0.964 | 0.983 | 0.027 / 0.009 |
| Q20 | 0.984 | 0.964 | 0.984 | 0.028 / 0.009 |

**`LIMIT_BAL`–`PAY_0` (NMI Real / Syn · 기여도 비중 · 순위)**

| 설정 | W1 전체 (276쌍) | W2 연체 (253쌍) | W2 비연체 (253쌍) |
|---|---|---|---|
| EW10 (논문) | 0.037 / 0.013 · 0.3% · 51위 | 0.044 / 0.017 · 0.2% · 64위 | 0.033 / 0.014 · 0.2% · 77위 |
| EW20 | 0.034 / 0.012 · 0.2% · 57위 | 0.042 / 0.018 · 0.1% · 70위 | 0.032 / 0.014 · 0.1% · 84위 |
| Q10 | 0.035 / 0.012 · 0.1% · 115위 | 0.040 / 0.017 · 0.1% · 130위 | 0.033 / 0.013 · 0.1% · 140위 |
| Q20 | 0.032 / 0.011 · 0.1% · 125위 | 0.040 / 0.018 · 0.1% · 134위 | 0.030 / 0.014 · 0.1% · 144위 |

다른 focus pair (W1): `LIMIT_BAL`–target 0.010–0.014 → 0.002, `PAY_0`–target 0.078 → 0.081 (범주형끼리라 설정과 무관). W2 연체의 기여도 상위는 모든 설정에서 **`BILL_AMT` 월별 쌍**이다 (예: Q10 `BILL_AMT1`–`BILL_AMT2` 0.632 → 0.538).

### 9.4 관찰 · 해석

**관찰**
1. **UCI에서는 구간 방식이 결과를 거의 바꾸지 않는다.** wNMIS는 모든 설정에서 0.984–0.988 (W1)이고, 연체 < 비연체 순서와 floor gap의 방향도 같다.
2. **`LIMIT_BAL`–`PAY_0` 의존은 모든 설정에서 Real의 약 35–45% 수준으로 약해져 있다** (예: EW10 0.037 → 0.013). 하지만 NMI 값 자체가 작아 기여 비중은 0.1–0.3%다. 분위수 구간에서는 다른 쌍들의 NMI가 커져 순위가 오히려 내려간다.
3. `LIMIT_BAL`–target 의존도 Real의 약 1/5로 약해졌다 (0.014 → 0.003 수준).
4. 오차 기여의 상위는 계속 `BILL_AMT` 월별 쌍이다.

**해석** (추정)
- Sparkov(`amt`)와 달리 `LIMIT_BAL`은 고유값이 81개인 계단형이라, 등간격 구간에서도 이미 값이 여러 구간으로 나뉜다. 그래서 EXP-007에서 본 "등간격 이산화가 구조를 가림" 문제는 여기서 생기지 않는다. **§9의 이산화 효과는 꼬리가 긴 연속 변수에 특이한 현상**으로 보인다.
- EXP-009의 `LIMIT_BAL` × `PAY_0` 조건부 차이는 pairwise NMI로도 "의존이 약 1/3로 줄어듦"으로 보이지만, 가중 평균인 wNMIS에는 거의 반영되지 않는다 (EXP-007 §9와 같은 결론).
- §10 분해는 의존성 손상의 2/3가 수치형–범주형 교차라고 했지만, wNMIS 기여도 상위는 수치형끼리(`BILL_AMT`)다. 두 지표가 보는 것이 다르다 (C2ST는 다변량 결합, NMI는 이산화된 쌍). 서로 모순은 아니지만, 어느 쌍이 C2ST 차이를 만드는지는 이 결과로 알 수 없다.

---

## 10. 후속 분석 B — XGB-C2ST 분해 (Zhang 2026) (2026-09-28 추가)

> EXP-007 §10과 같은 분석을 UCI + TabPC에 적용한다. **사후 분석**이며 본 결과(§4)는 바꾸지 않는다.

### 10.1 질문

§4.1에서 표본 수를 맞춘 C2ST는 연체 0.851 · 비연체 0.772로 두 class 모두 높았다. 각 class에서 구분을 만드는 것은 **열별 분포 차이**인가, **의존성 손상**인가, 특히 **수치형–범주형 교차**인가?

### 10.2 설정 (사전 고정 — EXP-007 §10.3과 같음)

- 성분: full · marg (열마다 독립 순열) · dep = full − marg · cross (범주형 묶음 재짝지음) · dep_cross = full − cross · FF 기준 c2st(Real, Π Real). 정의는 Zhang (arXiv 2607.21636 v5 §3).
- 판별기 · CV: §2와 같은 C2ST (SDMetrics 루프, 기본 XGBoost, 3-fold). full은 §4.1 C2 값과 같아야 한다 (재현 확인).
- 데이터: §4.1 C2와 같은 추출 (matched n = 5,370, 30회), 연체 · 비연체, 23컬럼 (target 제외). 수치형 묶음 14 · 범주형 묶음 9.
- 성분은 raw AUC로 계산. 순열 seed `SeedSequence([42, 3, target, repeat])`. Oracle은 계산하지 않는다 (연체 Real을 거의 모두 씀).
- 해석 틀 (경계값 없음): marg가 크면 class 조건부 열별 분포 차이, dep가 크면 의존성 손상, dep_cross가 dep의 대부분이면 수치형–범주형 교차. EXP-007 §10.5 (Sparkov + TabDiff: Fraud marg − 0.5 ≈ 78%, dep 0.074, dep_cross 0.049)와 나란히 보고한다.
- 참고: Zhang은 "default" 데이터의 **TabDiff**에서 dep ≈ +0.055를 보고했다. 이 분석은 **TabPC**이고 프로토콜도 달라 직접 비교하지 않는다.

### 10.3 한 일

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-28 | 설계 사전 고정 (§10.2) | — | — | ✅ |
| 2026-09-28 | 본 실행 (30회 × 연체 · 비연체 × 4 C2ST, CPU, 약 3분). 구간 민감도와 **병렬로** 스크립트와 같은 인자로 실행. **60개 추출 모두 full = §4.1 C2 값 (raw · paper 모두 동일)** | `evaluate_stronger_fidelity.py --c2st-decomposition` | `results/fidelity/default_credit/stronger_metrics_c2st_decomposition/` | ✅ |

### 10.4 결과

> 출처: `results/fidelity/default_credit/stronger_metrics_c2st_decomposition/` — `c2st_decomposition_summary.csv`, `c2st_decomposition_runs.csv`, `c2st_runs.csv`. raw AUC 기준, 괄호는 30회의 2.5 / 97.5 백분위. 연체 = 스크립트의 `fraud`.

| 성분 | **UCI + TabPC 연체** | UCI + TabPC 비연체 | 참고: Sparkov + TabDiff Fraud (EXP-007 §10.5) |
|---|---|---|---|
| full | 0.851 [0.845, 0.857] | 0.772 [0.759, 0.784] | 0.838 |
| marg (열마다 섞은 뒤) | **0.588** [0.582, 0.596] | **0.514** [0.503, 0.529] | 0.764 |
| **dep** = full − marg | **0.263** [0.253, 0.273] | **0.258** [0.242, 0.276] | 0.074 |
| cross (범주형 묶음 재짝지음) | 0.676 [0.668, 0.684] | 0.602 [0.591, 0.620] | 0.789 |
| **dep_cross** = full − cross | **0.175** [0.166, 0.185] | **0.169** [0.152, 0.186] | 0.049 |
| FF 기준 | 1.000 | 1.000 | 0.999 |

비율 (30회 중앙값): marg − 0.5가 full − 0.5에서 차지하는 비중은 연체 0.25 · 비연체 0.05 (Sparkov Fraud 약 0.78). dep_cross / dep = 연체 0.66 · 비연체 0.66 (Sparkov Fraud 0.66).

### 10.5 관찰 · 해석

**관찰**
1. **UCI + TabPC의 구분은 대부분 의존성 손상에서 온다.** 의존성을 없애면 AUC가 연체 0.851 → 0.588, 비연체 0.772 → 0.514로 떨어진다. dep는 두 class 모두 약 0.26이다.
2. **열별 분포 차이(marg)는 작다.** 비연체는 0.514로 거의 0.5이고, 연체도 0.588이다.
3. **의존성 손상의 약 2/3는 수치형–범주형 교차에서 온다** (두 class 모두 dep_cross / dep = 0.66).
4. **Sparkov + TabDiff와 정반대 구성이다.** Sparkov Fraud는 구분의 약 78%가 marg에서 왔고 dep는 0.074였다. UCI + TabPC는 약 75–95%가 의존성에서 오고 dep가 3배 이상 크다. 교차 비중(2/3)만은 두 조합이 같다.

**해석** (추정)
- §4.1의 "두 class 모두 높음"은 **class 조건부 열별 분포가 틀려서가 아니라, 열 사이 관계가 전반적으로 약해졌기 때문**으로 보인다. EXP-008의 marginal 지표(KS 0.992)가 높은 것과도 맞는다: TabPC는 각 열의 분포는 잘 맞추지만 관계를 덜 재현한다.
- 수치형–범주형 교차 비중이 크다는 점은 EXP-009의 `LIMIT_BAL` × `PAY_0` 조건부 차이, 그리고 wNMIS에서 `LIMIT_BAL`–`PAY_0` NMI가 약 1/3로 줄어든 관찰(§4.2)과 같은 방향이다.
- TabPC는 chow-liu tree(열 사이 관계를 트리 하나로 근사)를 쓰는데(EXP-008 §2.3), 이 구조가 여러 열이 얽힌 의존성을 담기 어렵다는 가능성과 맞는다. 모델 내부는 확인하지 않았다.
- 따라서 "높은 marginal 뒤에 숨은 차이"는 두 조합 모두에서 나타나지만, **그 차이의 종류가 다르다**: Sparkov + TabDiff는 target 조건부 열별 분포, UCI + TabPC는 열 사이 의존성. 데이터와 모델이 모두 달라 어느 쪽 때문인지는 가를 수 없다.
- Zhang이 보고한 default · TabDiff dep ≈ 0.055와는 모델 · 프로토콜이 달라 비교하지 않는다. 같은 UCI 데이터의 TabDiff · TabSyn(팀원 결과, `합성표/default_credit/`)에 같은 분해를 적용하면 "데이터 때문인가 모델 때문인가"를 가를 수 있다.
