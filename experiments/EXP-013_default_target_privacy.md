# EXP-013 · default_credit — 타겟 class별 · subgroup별 privacy와 fidelity 연결 (UCI Default: TabPC · TabSyn · TabDiff)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-29 ~ (진행 중) |
| **상태** | 🟡 진행 중 |
| **데이터셋** | UCI Default — Real Train 24,300 (연체 5,375) · External Real Test 3,000 (연체 664, non-member control로 재사용) · 각 모델 Synthetic 24,300 |
| **생성 모델** | 새로 학습하지 않음 — TabPC (EXP-008), TabSyn · TabDiff (팀원 결과, EXP-012와 같은 파일) |
| **평가 모델** | 없음 (기존 DCR 기반 MIA 점수를 class · subgroup별로 나눔 + SDMetrics DCR) |
| **평가 축** | Privacy (class별 · local) × Fidelity (EXP-012 class별 C2ST) |
| **한 줄 결론** | **MIA 위험은 연체 class에 더 크다** — TabSyn · TabDiff에서 AUC(연체) − AUC(비연체)의 CI가 0을 넘는다 (TabDiff 연체 0.563 [0.529, 0.593] vs 비연체 0.519). 그런데 **class별 fidelity(C2ST)는 TabDiff에서 두 class가 같다** (0.588 vs 0.590). 즉 class별 privacy 차이는 class별 fidelity 차이로 설명되지 않는다. 모델 간에는 "fidelity가 좋을수록 MIA가 높은" 방향이 두 class 모두에서 보인다 (점 3개, 검정 없음). 비전형 레코드 쪽 위험 증가는 사전 기준(CI 비겹침)을 충족하지 못했다 |

---

## 1. 왜 했나

지금까지 fidelity는 전체 → class 조건부 → subgroup · 열 단위로 쪼개 보았다 (EXP-003 ~ 012). 그 결과 **전체 지표가 좋아도 특정 class · 조건에서 손상이 숨어 있음**을 확인했다. 그러나 privacy는 아직 **전체 데이터 한 숫자**로만 보고 있다 (`results/summary/default_credit/model_comparison.md`).

전체 privacy 결과에서 눈에 띄는 점: fidelity가 가장 좋은 TabDiff(C2ST 0.645)만 MIA ROC-AUC CI가 0.5를 벗어난다 (0.528 [0.513, 0.542]). exact match도 가장 많다 (27건). Utility 유지율은 세 모델이 거의 같다 (97.0–97.6%).

> 질문 1: privacy 위험(MIA)이 **target class별로 다른가?** fidelity 손상처럼 한 class에 몰리는가?
> 질문 2: 위험이 **희소 · 비전형적인 subgroup 레코드**(예: `PAY_0` ≥ 2, 고한도, 주변에 비슷한 Real이 적은 행)에 몰리는가?
> 질문 3: class별 fidelity(EXP-012 class별 C2ST)와 class별 privacy 위험은 **같은 방향으로 움직이는가?**

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| Privacy가 전체 한 숫자 | class별 · subgroup별로 나눔 |
| Fidelity–Privacy 관계를 본 적 없음 | EXP-012 class별 C2ST와 나란히 기술 (연관 검정은 하지 않음, 점 6개) |
| MIA 점수 파일에 행 식별 정보 없음 | 원 스크립트와 같은 seed로 query를 재구성하고, 다시 계산한 거리가 저장된 점수와 같은지 확인 |

이 실험 뒤에 privacy–utility(–fidelity) 곡선 실험(EXP-016: TabDiff checkpoint + DCR 필터)을 이어서 한다.

---

## 2. 설정 (사전 고정 — class · subgroup별 privacy 값을 보기 전에 확정)

### 2.1 데이터

| Split | Rows | 비연체 | 연체 | 용도 |
|---|---:|---:|---:|---|
| Real Train | 24,300 | 18,925 | 5,375 | 생성 모델 학습. MIA member 추출 원천 |
| External Real Test → control | 3,000 → **2,994** | 2,331 | 663 | non-member control (Train+Validation과 값이 완전히 같은 6행 제외, 기존 privacy 평가와 동일). **Utility 최종 평가에 이미 쓴 데이터의 재사용**이다 |
| MIA member | 2,994 | 2,331 | 663 | Train에서 class 비율을 control과 맞춰 추출 (seed 42, 기존과 동일) |
| Synthetic | 24,300 × 3 | | 연체 TabPC 5,370 · TabSyn 5,399 · TabDiff 4,937 | |

- Validation은 읽지 않는다 (제외 판정에만 쓰는 기존 로직 그대로).

### 2.2 공격 · 지표

| ID | 분석 | 정의 | 역할 |
|---|---|---|---|
| **P1** | class별 MIA ROC-AUC | 기존 공격(가장 가까운 Synthetic 행까지의 mixed-type DCR, target 열 포함, 점수 = −DCR)을 **그대로** 쓰고 query를 target 값으로 나눔. member 연체 vs non-member 연체, 비연체도 같게 | **Primary** |
| P1-diff | 차이 | AUC(연체) − AUC(비연체), bootstrap 1,000회 (member · non-member를 class 안에서 따로 복원추출), seed 42 | Primary 판정 |
| P2 | class별 DCR Overfitting | SDMetrics `DCROverfittingProtection`에 class별 부분집합(Train\|c, Syn\|c, control\|c) 입력. subsample 600 (연체 control 663보다 작게, 두 class 같은 값), 20회, `np.random.seed(42)` | 보조 |
| P3 | class별 exact match | Synthetic 중 Real Train과 23열 + target이 완전히 같은 행 수, class별 | 보조 (기술) |
| **L1** | subgroup MIA AUC: `PAY_0` | {−2, −1} · {0} · {1} · {≥ 2} (class 합침) | local |
| L2 | subgroup MIA AUC: 한도 구간 | Real Train `LIMIT_BAL` 분위수 0.5 / 0.75 / 0.9 / 0.95 (EXP-009 · 011과 같은 경계) | local |
| **L3** | 비전형성 사분위별 MIA AUC | 비전형성 = query 행에서 **다른** Real Train 행까지의 최소 DCR (member는 자기 자신 제외 = 두 번째로 가까운 거리, non-member는 가장 가까운 거리). query 전체(5,988)의 사분위로 Q1(전형) ~ Q4(비전형) | row-level |
| F | Fidelity 연결 | EXP-012 class별 C2ST full · dep (matched n = 4,937) vs P1 (모델 3 × class 2 = 6점) | 기술만 |

- subgroup은 control n ≥ 50인 것만 해석한다 (모두 파일에는 저장). 모든 subgroup AUC에 bootstrap 1,000회 CI를 붙인다.
- 새 공격 · threshold 튜닝 · 재학습은 없다.

### 2.3 재현 확인 (본 분석 전)

- 기존 `evaluate_tabpc_default_privacy.py`의 함수(`exclude_seen_value_rows`, `balanced_member_sample`, `min_mixed_dcr`)로 query를 재구성해 거리를 다시 계산하고, 세 모델 모두 `results/privacy/default_credit/{model}_main/mia_distance_scores.csv`와 **값 · 순서가 같은지** 확인한다. 다르면 중단한다.
- 전체 MIA AUC가 기존 `mia_summary.json` 값과 같은지 확인한다.

### 2.4 해석 규칙 (사전 고정)

- **질문 1**: P1-diff의 95% CI가 0을 포함하지 않으면 "이 모델에서 MIA 위험이 class별로 다르다"고 보고한다. 포함하면 "차이는 확인되지 않았다" (연체 663행이라 검정력이 낮아 **차이가 없다는 증거로 쓰지 않는다**).
- **질문 2**: subgroup AUC의 CI 하한 > 0.5이면 "그 subgroup에서 member 신호가 있다"고 기술한다. L3에서 Q4 AUC > Q1 AUC이고 두 CI가 겹치지 않으면 "비전형 레코드에 위험이 더 크다"고 기술한다.
- **질문 3**: 점이 6개라 연관 검정을 하지 않는다. class별 C2ST가 높은(fidelity가 나쁜) 쪽의 MIA AUC가 높은지 낮은지 **방향만** 적는다.
- 모든 privacy 지표는 record-level **proxy**이며 formal guarantee가 아니다. control이 Utility에 쓴 Test의 재사용이라는 점을 결과와 함께 적는다.

### 2.5 실행

- `scripts/evaluate_target_privacy_default.py` (새 스크립트, 기존 privacy 스크립트의 함수를 import해서 재사용). `min_mixed_dcr`에 `k`(가장 가까운 k개) 옵션을 추가하되 기본값 1은 기존 동작 그대로.
- conda env `tabdiff` (sdmetrics 0.31.1, 원래 privacy 평가 환경 — 설계 시 `tabpc`로 적었으나 1차 실행 실패 후 변경, §3), CPU, seed 42.

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-29 | 설계 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-29 | `min_mixed_dcr`에 `k` 옵션 추가 (k = 1 경로는 코드 그대로). 검증: 무작위 100 × 3,000행에서 k = 3의 첫 열 = k = 1, brute-force top-3와 일치 | `evaluate_tabpc_default_privacy.py` | — | ✅ |
| 2026-09-29 | 1차 실행 ❌: `tabpc` env(sdmetrics 0.24.0)에서 ① 재구성 거리가 저장값과 최대 1e-16 차이(numpy 버전 차이로 추정, AUC는 동일) → 허용 오차 1e-12로 변경, ② `compute_breakdown`이 `table_name`을 받지 않아 중단. 원래 privacy 평가 환경인 `tabdiff` env(sdmetrics 0.31.1)로 변경 | `evaluate_target_privacy_default.py` | — | ❌ |
| 2026-09-29 | 본 실행 (CPU, 수 분). **재현 확인: 세 모델 모두 label · target 순서 동일, 거리 차이 0.0, 전체 AUC = 저장값** | `evaluate_target_privacy_default.py` (`tabdiff` env) | `results/privacy/default_credit/target_privacy/` | ✅ |

---

## 4. 결과

> 출처: `results/privacy/default_credit/target_privacy/` — `reproduction_check.csv`, `class_mia.csv`, `class_mia_diff.csv`, `class_dcr.csv`, `class_exact_match.csv`, `subgroup_mia.csv`, `fidelity_link.csv`, `query_scores_{model}.csv`. 괄호는 bootstrap 95% CI.
> MIA AUC **→0.5** (클수록 member가 Synthetic에 더 가까움 = 위험). 연체 = target 1.

### 4.1 P1 · class별 MIA (Primary)

| 모델 | 전체 (기존) | 비연체 (n 2,331 / 2,331) | **연체** (n 663 / 663) | **연체 − 비연체** | §2.4 판정 |
|---|---:|---:|---:|---:|:---:|
| TabPC | 0.502 | 0.501 [0.484, 0.517] | 0.509 [0.477, 0.540] | +0.008 [−0.027, 0.047] | 차이 확인 안 됨 |
| TabSyn | 0.502 | 0.495 [0.478, 0.512] | 0.530 [0.496, 0.559] | **+0.034** [0.001, 0.070] | **class별로 다름** |
| TabDiff | 0.528 | 0.519 [0.501, 0.535] | **0.563** [0.529, 0.593] | **+0.044** [0.009, 0.080] | **class별로 다름** |

가장 가까운 Synthetic까지 DCR 중앙값 (`query_scores_*.csv`에서 계산, member / non-member):

| 모델 | 비연체 | 연체 |
|---|---|---|
| TabPC | 0.00614 / 0.00618 | 0.01114 / 0.01083 |
| TabSyn | 0.00603 / 0.00590 | 0.00924 / 0.01136 |
| TabDiff | 0.00573 / 0.00593 | **0.00856 / 0.01158** |

### 4.2 P2 · P3 · class별 DCR Overfitting · exact match (보조)

| 모델 | DCR score ↑ 비연체 / 연체 | closer_to_training ↓ 비연체 / 연체 | exact match 비연체 / 연체 (Synthetic 행 대비) |
|---|---|---|---|
| TabPC | 0.950 / 0.962 | 0.470 / 0.501 | 8 (0.04%) / 1 (0.02%) |
| TabSyn | 0.964 / 0.941 | 0.476 / 0.523 | 17 (0.09%) / 2 (0.04%) |
| TabDiff | 0.954 / **0.906** | 0.477 / **0.543** | 18 (0.09%) / **9 (0.18%)** |

subsample 600, 20회. SDMetrics는 control이 Train의 절반보다 작다는 경고를 냈다 (기존 전체 평가와 같은 상황).

### 4.3 L1–L3 · subgroup MIA (class 합침, 모든 subgroup control n ≥ 50)

| subgroup | TabPC | TabSyn | TabDiff |
|---|---|---|---|
| PAY_0 −2, −1 | 0.491 | 0.496 | 0.523 [0.494, 0.551] |
| PAY_0 0 | 0.507 | 0.500 | 0.521 [0.501, 0.540] |
| PAY_0 1 | 0.528 | 0.514 | **0.561** [0.517, 0.606] |
| PAY_0 ≥ 2 | 0.493 | 0.524 | **0.549** [0.506, 0.588] |
| 한도 B01 (≤ 140k) | 0.498 | 0.494 | 0.524 [0.503, 0.545] |
| B02 | 0.519 | 0.513 | 0.533 [0.503, 0.560] |
| B03 | 0.501 | 0.514 | 0.541 [0.505, 0.577] |
| B04 (n 103 / 116) | 0.527 | 0.530 | 0.544 [0.467, 0.619] |
| B05 (n 157 / 142) | 0.504 | 0.510 | 0.542 [0.480, 0.607] |
| 비전형성 Q1 (전형) | 0.526 [0.496, 0.558] | 0.517 | 0.548 [0.518, 0.577] |
| Q2 | 0.516 | 0.490 | 0.531 [0.502, 0.561] |
| Q3 | 0.479 | 0.515 | 0.540 [0.512, 0.568] |
| Q4 (비전형) | 0.511 [0.482, 0.541] | 0.523 [0.494, 0.552] | **0.581** [0.553, 0.611] |

- TabPC · TabSyn은 CI 하한 > 0.5인 subgroup이 **없다**. TabDiff는 PAY_0 −2/−1, 한도 B04 · B05를 뺀 모든 subgroup에서 CI 하한 > 0.5.
- L3 판정 (§2.4: Q4 > Q1이고 CI 비겹침): TabDiff Q4 0.581 > Q1 0.548이지만 **CI가 겹친다 → 기준 미충족**. TabPC · TabSyn도 미충족.
- 비전형성 사분위의 연체 비중: Q1 186 / 1,497 → Q4 512 / 1,497. 비전형성과 class가 겹쳐 있다.

### 4.4 F · class별 fidelity와 나란히 (EXP-012 C2ST, matched n = 4,937)

| 모델 | class | C2ST full ↓(→0.5) | dep | MIA AUC |
|---|---|---:|---:|---:|
| TabPC | 연체 | 0.847 | 0.260 | 0.509 |
| | 비연체 | 0.765 | 0.251 | 0.501 |
| TabSyn | 연체 | 0.661 | 0.117 | 0.530 |
| | 비연체 | 0.653 | 0.108 | 0.495 |
| TabDiff | 연체 | 0.588 | 0.042 | 0.563 |
| | 비연체 | 0.590 | 0.059 | 0.519 |

---

## 5. 관찰 · 해석

**관찰**
1. **TabSyn · TabDiff에서 MIA 위험이 연체 class에 더 크다** (연체 − 비연체 +0.034 · +0.044, CI가 0을 넘음). TabPC는 차이가 확인되지 않았다.
2. 전체 MIA에서 TabDiff만 CI가 0.5를 벗어났던 것은 **연체 class가 크게 끌어올린 결과**다 (연체 0.563 vs 비연체 0.519). TabSyn은 전체 0.502로 위험이 없어 보였지만, **연체만 보면 0.530** (CI 하한 0.496)이다.
3. 보조 지표도 같은 방향이다. TabDiff 연체는 DCR Overfitting이 0.906으로 가장 낮고, Synthetic 연체 행 중 Train에 더 가까운 비율이 0.543이다. exact match 비율도 비연체의 2배다 (0.18% vs 0.09%). TabSyn 연체도 closer_to_training 0.523으로 비연체(0.476)보다 높다.
4. **Real 연체 레코드는 원래 서로 멀다.** non-member 기준으로 가장 가까운 Synthetic까지의 거리가 연체 약 0.011, 비연체 약 0.006이다. TabDiff는 연체 member를 non-member보다 약 26% 더 가깝게 재현한다 (0.0086 vs 0.0116).
5. **class별 fidelity 차이는 class별 privacy 차이와 맞지 않는다.** TabDiff는 C2ST가 두 class에서 같지만 (0.588 vs 0.590) MIA는 연체가 더 높다. TabPC는 반대로 연체 C2ST가 더 나쁘지만 (0.847 vs 0.765) MIA 차이가 없다.
6. **모델 사이에서는** 두 class 모두 C2ST가 낮을수록(fidelity 좋음) MIA가 높다 (연체: TabPC 0.847 / 0.509 → TabSyn 0.661 / 0.530 → TabDiff 0.588 / 0.563). 점이 3개뿐이라 검정하지 않았다.
7. subgroup 위험은 TabDiff에서 **넓게 퍼져 있다** (대부분의 PAY_0 · 한도 subgroup에서 CI 하한 > 0.5). 비전형 레코드(Q4)에서 가장 크지만 (0.581), 사전 기준(Q1과 CI 비겹침)은 충족하지 못했다.

**해석** (추정 — 단정하지 않음)
- **"전체 privacy 숫자가 안전해 보여도 target class에서는 위험이 드러난다"**는 점에서, fidelity에서 본 현상(전체는 좋고 조건부는 나쁨)과 **같은 구조**가 privacy에도 있다. 특히 TabSyn은 전체 MIA만 보면 TabPC와 구분되지 않는다.
- 연체 쪽 위험이 큰 이유로 가능한 설명: 연체 레코드는 더 드물고 서로 멀어서(관찰 4), 생성 모델이 특정 레코드 근처를 재현하면 그것이 더 쉽게 드러난다. 이는 "희소하거나 비전형적인 레코드가 더 노출된다"는 기존 MIA 연구의 일반적 관찰과 같은 방향이다. 다만 이 실험에서는 비전형성 효과가 class 효과와 겹쳐 있어(Q4에 연체가 많음) 둘을 분리하지 못했다.
- 모델 간 방향(관찰 6)은 **fidelity–privacy trade-off의 후보 신호**다. 그러나 모델 구조 · 학습 설정이 모두 달라서 이 방향이 "fidelity를 높이면 privacy가 나빠진다"는 뜻인지 알 수 없다. 이를 **한 모델 안에서** 확인하는 것이 EXP-016의 목적이다 (TabDiff checkpoint · DCR 필터).
- class별 C2ST는 "분포가 얼마나 다른가"이고 MIA는 "특정 학습 레코드에 얼마나 가까운가"라서, 한 class 안에서 두 값이 따로 움직이는 것(관찰 5)이 모순은 아니다. **class별 fidelity만으로 class별 privacy를 추정할 수 없다**고 본다.
- 효과 크기는 작다 (AUC 최대 0.56–0.58). formal guarantee가 아닌 proxy 공격 하나의 결과다.

---

## 6. 한계 · 이슈

- **Non-member control은 전용 Privacy Holdout이 아니다** — Utility 최종 평가에 쓴 External Test를 재사용했다 (기존 privacy 평가와 같음, 사용자 확인 2026-09-29).
- 연체 control 663행. class별 · subgroup별 CI가 넓다.
- TabPC는 전처리 · 구조를 Train+Validation 27,000행으로 만든다. TabSyn은 VAE checkpoint 선택에 Validation을 쓴다 (control에는 Validation을 쓰지 않음).
- 각 모델 생성 1회.
- 공격은 DCR 최근접 한 종류다. 더 강한 공격(shadow model, density 기반 등)에서는 값이 다를 수 있다.
- 비전형성은 Real Train 기준 거리라 class · subgroup과 겹친다. class 안에서 나눈 비전형성 분석은 하지 않았다 (사전 설계에 없음).

---

## 7. 다음 단계 (TODO)

- [x] 본 실행 · 결과 기록 (2026-09-29)
- [ ] (선택) class 안 비전형성 사분위 — 사후 분석으로 표시해 따로 기록
- [ ] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md`에 추가
- [ ] EXP-016: privacy–utility–fidelity 곡선 (처음에 EXP-014로 계획했으나 그 번호는 팀원의 fraud_detection TabPC 실험이 사용) (TabDiff checkpoint 2000–8000 + DCR 필터, control은 Test 재사용)

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 42 (member 추출 · bootstrap · DCR subsample) |
| 입력 | Train · Validation · Test · Synthetic 3개 (SHA256은 기존 `results/privacy/default_credit/*/summary.json`과 같아야 함) |
| 결과 위치 | `results/privacy/default_credit/target_privacy/` |
| 실행 명령 | `OMP_NUM_THREADS=8 /home/youngseok3/.conda/envs/tabdiff/bin/python scripts/evaluate_target_privacy_default.py` (로그 `run.log`) |
| 환경 | conda env `tabdiff` (원래 privacy 평가 환경) · sdmetrics 0.31.1 · numpy 1.26.4 · pandas 2.3.3 · scikit-learn 1.7.2 |
