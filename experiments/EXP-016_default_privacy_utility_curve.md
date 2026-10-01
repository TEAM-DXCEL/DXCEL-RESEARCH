# EXP-016 · default_credit — Fidelity–Utility–Privacy 곡선 (UCI Default + TabDiff: 학습 진행 · DCR 필터)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-30 ~ (진행 중) |
| **상태** | 🟡 진행 중 |
| **데이터셋** | UCI Default — Real Train 24,300 (연체 5,375) · External Real Test 3,000 (연체 664, Utility 평가 + privacy control 재사용) |
| **생성 모델** | 새로 학습하지 않음 — 팀원이 학습한 UCI TabDiff(`default_credit_main_baseline`)의 **저장된 checkpoint에서 다시 샘플링**만 한다 |
| **평가 모델** | XGBoost (TRTR / TSTR / C2ST) — 기존 UCI 모델 비교와 같은 스크립트 |
| **평가 축** | Fidelity · Utility · Privacy (한 점수로 합치지 않음) |
| **한 줄 결론** | **Utility는 두 손잡이 모두에서 거의 움직이지 않았고(TSTR PR-AUC 0.538–0.556), 움직인 것은 fidelity와 privacy였다.** ① 학습 진행: 사전 기준상 trade-off가 관찰됐지만(epoch 2000 → 8000에서 C2ST 0.669 → 0.647, MIA 0.524 → 0.528, seed 3개 모두 같은 방향) MIA 변화는 bootstrap CI(±0.014)보다 훨씬 작고, epoch 4000 이후에는 거의 변하지 않는다. ② DCR 필터: 25% 이상 제거하면 전체 MIA가 0.5 근처로 내려가지만(0.528 → 0.503 → 0.494) C2ST가 0.647 → 0.679 → 0.738로 나빠진다. ③ **필터는 비연체의 member 신호만 지운다** — q = 25에서 전체 MIA는 0.503인데 연체는 0.548 [0.514, 0.578]로 남는다 |

---

## 1. 왜 했나

EXP-013에서 UCI 세 모델을 비교하니 **fidelity가 좋은 모델일수록 MIA가 높은 방향**이 보였다 (C2ST / 연체 MIA: TabPC 0.847 / 0.509 → TabSyn 0.661 / 0.530 → TabDiff 0.588 / 0.563). Utility 유지율은 세 모델이 거의 같았다 (97.0–97.6%). 그러나 점이 3개이고 모델 구조가 모두 달라, 이것이 trade-off인지 모델 차이인지 가를 수 없었다.

> 질문 1 (학습 진행): **한 모델 안에서** 학습이 진행될수록 fidelity는 좋아지고 privacy(MIA)는 나빠지는가? Utility는 어떻게 움직이는가?
> 질문 2 (사후 필터): Real Train과 너무 가까운 합성 행을 제거하면 MIA가 내려가는가? 그 대가로 fidelity · utility를 얼마나 잃는가?
> 질문 3 (class별): EXP-013에서 위험이 더 컸던 **연체 class**도 같은 곡선을 따르는가?

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| 모델 간 비교 (점 3개, 구조가 다름) | 한 모델의 checkpoint 4개 + 필터 강도 5개 |
| 생성 1회 | checkpoint마다 샘플링 seed 3개 |
| Privacy를 움직이는 손잡이가 없었음 | 학습 길이 (간접) · DCR 필터 (직접) |

손잡이 선택(checkpoint + DCR 필터)과 control(Test 재사용)은 사용자 확인 (2026-09-29).

---

## 2. 설정 (사전 고정 — 새 샘플의 평가 결과를 보기 전에 확정)

### 2.1 데이터

| Split | Rows | 연체 | 용도 |
|---|---:|---:|---|
| Real Train | 24,300 | 5,375 | TabDiff 학습(기존). Fidelity의 Real 기준, TRTR 학습, MIA member 원천, DCR 필터 기준 |
| Validation | 2,700 | | 읽지 않음 (control 제외 판정에만 쓰는 기존 로직) |
| External Real Test | 3,000 | 664 | TRTR / TSTR 평가. privacy non-member control로 **재사용** (기존 UCI 평가 · EXP-013과 같음) |
| Synthetic | 24,300 / 점 | | 모든 점을 **같은 행 수**로 맞춘다 |

### 2.2 모델 · checkpoint

| 항목 | 내용 |
|---|---|
| 모델 | 공식 TabDiff, `TabDiff/tabdiff/ckpt/default_credit_main/default_credit_main_baseline/` (8,000 epoch, batch 4,096, lr 1e-3, EMA 0.997, diffusion 50 step — `config.pkl`). 코드 · 가중치는 수정하지 않는다 |
| 샘플링 | 공식 `Trainer`에 checkpoint를 불러와 `sample_synthetic(n, ema=False)` 호출 (EXP-001 `sample_tabdiff_final_8000.py`와 같은 경로). batch 10,000. 새 스크립트 `scripts/sample_tabdiff_checkpoint.py` |
| 무결성 | 24,300 × 24, NaN · inf · 잘못된 target이 있으면 **그 점을 실패로 기록** (행을 걸러내지 않음) |

### 2.3 곡선의 점

**A. 학습 진행 축** (간접 손잡이)

| 점 | checkpoint | 샘플링 seed |
|---|---|---|
| A-2000 · A-4000 · A-6000 · A-8000 | non-EMA `model_{2000,4000,6000,8000}.pt` | 42 · 43 · 44 |
| A-best (기준점) | `best_ema_model_1.6069_6301.pt` (기존 UCI 비교에 쓴 주 모델) | 42 · 43 · 44 |
| (참고) 기존 점 | `data/synthetic/default_credit/tabdiff_main_24300.csv` — 공식 test mode가 같은 best EMA에서 만든 샘플. 기존 결과를 그대로 인용 | — |

- `ema_model_{N}.pt`는 denoiser 가중치만 저장되어 있고 noise schedule이 없어 공식 경로로 불러올 수 없다. 그래서 축은 **non-EMA** 계열로 통일한다. A-best는 EMA 가중치라 축 위의 점이 아니라 기준점으로만 둔다.

**B. DCR 필터 축** (직접 손잡이)

| 항목 | 내용 |
|---|---|
| pool | A-best checkpoint에서 **48,600행** (seed 42) |
| 거리 | 기존 MIA와 같은 mixed-type DCR (24열, target 포함): 각 합성 행에서 **가장 가까운 Real Train 행**까지의 거리 |
| 필터 | pool에서 거리가 가장 작은 **q%**를 제거하고, 남은 행 중 생성 순서대로 앞 24,300행을 쓴다 |
| 강도 | q ∈ {0, 5, 10, 25, 50} → 점 B-q0 … B-q50 (q = 50이면 정확히 24,300행이 남음) |

- 필터는 데이터 보유자가 공개 전에 적용하는 사후 처리로 본다 (Real Train을 읽는다).

### 2.4 평가 (모든 점에 동일, 기존 스크립트 그대로)

| 축 | 지표 | 스크립트 | 비고 |
|---|---|---|---|
| Fidelity | **C2ST AUC (target 제외)** →0.5 · C2ST (target 포함) · KS Complement · wNMIS · SDMetrics · 연체 비율 | `evaluate_tabpc_default_fidelity.py` | 기존 UCI 모델 비교와 같은 설정 (XGB 300 trees, 5-fold) |
| Fidelity (class별) | class별 C2ST full · marg · dep (Zhang 분해) | `evaluate_stronger_fidelity.py --c2st-decomposition` | seed 42 점만 (A 5점 + B 5점). matched n = 이 10개 점의 합성 연체 수 최솟값 (단 4,937 이하), 30회 |
| Utility | **TSTR PR-AUC** ↑ · 유지율 · recall | `evaluate_tabpc_default_utility.py` | TRTR은 고정 (PR-AUC 0.5618) |
| Privacy | **MIA ROC-AUC** →0.5 (전체) · exact match · DCR Overfitting | `evaluate_tabpc_default_privacy(_exact).py` | 기존과 같은 공격 · control |
| Privacy (class별) | **연체 / 비연체 MIA AUC**, 연체 − 비연체 | `evaluate_target_privacy_default.py` (EXP-013, 입력 경로를 인자로 받도록 일반화) | |

- 세 축의 primary 지표: **C2ST (target 제외) · TSTR PR-AUC · MIA ROC-AUC**. 하나의 점수로 합치지 않고 2차원 그림 3개(privacy–utility, privacy–fidelity, fidelity–utility)로 본다.
- 기준선: TRTR PR-AUC 0.5618, MIA 0.5, C2ST 0.5.

### 2.5 해석 규칙 (사전 고정)

**질문 1 (학습 진행)** — A-2000 vs A-8000 비교
- seed 3개 **모두에서** C2ST가 내려가고 MIA AUC가 올라가면 → "학습이 진행될수록 fidelity는 좋아지고 MIA 위험은 커진다 (trade-off 관찰)"고 보고한다.
- 한쪽만 seed 3개 모두에서 같은 방향이면 그 축만 보고한다. 그 외에는 "일관된 방향이 확인되지 않았다".
- 중간 점(4000 · 6000)은 단조성 기술에만 쓴다. 점이 4개라 상관 검정은 하지 않는다.
- Utility: A-2000 vs A-8000의 PR-AUC 차이가 같은 checkpoint의 seed 간 범위(max − min)보다 크고 seed 3개 모두 같은 방향일 때만 "차이가 있다"고 적는다.

**질문 2 (필터)** — B-q0 대비
- B-q의 MIA AUC가 B-q0의 bootstrap 95% CI 하한보다 낮으면 → "필터가 MIA를 낮춘다".
- MIA AUC의 CI **상한이 0.5 미만**이면 → "필터가 반대 방향 신호를 만든다" (member가 non-member보다 **더 멀어짐**. 공격자가 부호를 뒤집으면 구분할 수 있으므로 안전해진 것으로 해석하지 않는다). 위험의 크기는 |AUC − 0.5|로 본다.
- 대가: B-q0 대비 C2ST · PR-AUC 변화. seed가 하나이므로 A축에서 잰 seed 간 범위보다 큰 변화만 "변화가 있다"고 적는다.
- **주의 (설계 시점에 인지)**: 공격(가장 가까운 합성 행까지의 DCR)과 방어(Train과 가까운 합성 행 제거)가 같은 거리를 쓴다. 이 필터는 이 공격에 유리하게 맞춰진 방어이므로, MIA가 내려가도 **다른 공격에 대한 보호로 일반화하지 않는다**.

**질문 3 (class별)**
- 각 점의 연체 / 비연체 MIA AUC와 CI를 기술한다. 연체 control이 663행이라 CI가 넓다 (EXP-013: ± 약 0.03).
- 필터가 class 비율을 바꾸는지(합성 연체 비율)를 함께 기록한다. 연체 레코드는 서로 멀어서(EXP-013 관찰 4) 필터가 비연체를 더 많이 제거할 가능성이 있다.

**공통**
- 관찰과 해석을 구분한다. 한 데이터 · 한 모델 · 한 번의 학습에서 나온 결과다.
- 모든 privacy 지표는 record-level proxy이며 formal guarantee가 아니다.

### 2.6 실행

- GPU 2에서 샘플링 (GPU 1은 팀원의 EXP-015 학습이 사용 중). 평가는 CPU, conda env `tabdiff` (class별 C2ST 분해만 기존과 같이 `tabpc`).
- 결과는 `results/curve/default_credit/tabdiff/<점 이름>/{fidelity,utility,privacy}/`, 합성 데이터는 `data/synthetic/default_credit/curve/`. 기존 결과 · 합성 파일은 건드리지 않는다.

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-30 | checkpoint · 공식 샘플링 경로 · 기존 평가 스크립트 확인, 설계 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-30 | 샘플러 작성 · smoke test (200행, 에러 여부와 컬럼만 확인). NFS I/O 지연으로 프로세스 시작에 수 분 걸려, 한 프로세스가 여러 점을 처리하는 드라이버로 구성 | `sample_tabdiff_checkpoint.py`, `run_exp016_curve.py` | — | ✅ |
| 2026-09-30 | 기존 스크립트를 재사용할 수 있게 함수로 분리 (`evaluate_default_generator.evaluate_synthetic`, `evaluate_target_privacy_default.run`). **EXP-013 결과 CSV 10개를 다시 만들어 기존 파일과 byte 단위로 동일함을 확인** | 〃 | (scratch) | ✅ |
| 2026-09-30 | 샘플링: A 15개(24,300행) + B pool(48,600행), GPU 2, NaN 0. **`A-best-s42`의 SHA-256이 기존 공식 샘플 `tabdiff_main_24300.csv`와 동일** (647c545f…) → 새 샘플러가 공식 test mode 샘플링을 그대로 재현 | `run_exp016_curve.py sample` | `data/synthetic/default_credit/curve/` | ✅ |
| 2026-09-30 | DCR 필터: pool → B-q00 … B-q50. `B-q00`은 `A-best-s42`와 같은 파일 (pool 앞 24,300행) | `run_exp016_curve.py filter` | `results/curve/default_credit/tabdiff/filter/` | ✅ |
| 2026-09-30 | 평가 20점 (실패 0). **`A-best-s42`의 C2ST · TSTR PR-AUC · MIA · DCR이 기존 UCI TabDiff 결과와 끝자리까지 동일** | `run_exp016_curve.py evaluate` | `results/curve/default_credit/tabdiff/<점>/` | ✅ |
| 2026-09-30 | class별 C2ST 분해 (seed 42 점 10개, matched n = 4,899 = 합성 연체 수 최솟값 `A-2000-s42`) | `run_exp016_class_c2st.sh 4899` | `…/<점>/fidelity_class_c2st/` | ✅ |
| 2026-09-30 | 집계 · 그림 | `run_exp016_curve.py aggregate`, `plot_exp016_curve.py` | `…/curve_points.csv`, `…/plots/` | ✅ |

---

## 4. 결과

> 출처: `results/curve/default_credit/tabdiff/curve_points.csv` (점별 원본은 `<점>/{fidelity,utility,privacy}/summary.json`, `<점>/privacy/target_privacy/`, `<점>/fidelity_class_c2st/`), `filter/filter_summary.csv`. 그림: `plots/fig1_tradeoff_planes.png`, `plots/fig2_filter_class_mia.png`.
> C2ST · MIA **→0.5**, PR-AUC **↑**. TRTR PR-AUC = 0.5618. MIA 괄호는 bootstrap 95% CI.

### 4.1 A · 학습 진행 축 (샘플링 seed 3개 평균, 괄호는 seed 간 범위 max − min)

| checkpoint | C2ST (target 제외) | KS Compl. | wNMIS | TSTR PR-AUC | 유지율 | MIA 전체 | MIA 연체 | MIA 비연체 | exact match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| epoch 2000 | 0.669 (0.003) | 0.985 | 0.988 | 0.547 (0.005) | 97.4% | 0.524 (0.005) | 0.554 (0.014) | 0.516 (0.008) | 27.7 |
| epoch 4000 | 0.647 (0.007) | 0.985 | 0.987 | 0.547 (0.018) | 97.3% | 0.528 (0.002) | 0.562 (0.018) | 0.519 (0.007) | 25.7 |
| epoch 6000 | 0.646 (0.004) | 0.985 | 0.988 | 0.544 (0.002) | 96.9% | 0.528 (0.002) | 0.562 (0.013) | 0.519 (0.007) | 25.7 |
| epoch 8000 | 0.647 (0.001) | 0.985 | 0.988 | 0.544 (0.007) | 96.9% | 0.528 (0.001) | 0.564 (0.015) | 0.519 (0.006) | 25.0 |
| best EMA (6301, 기준점) | 0.645 (0.005) | 0.985 | 0.988 | 0.543 (0.003) | 96.7% | 0.528 (0.002) | 0.562 (0.011) | 0.519 (0.007) | 25.7 |

한 점의 MIA bootstrap CI 폭: 전체 약 ± 0.014, 연체 약 ± 0.032.

**§2.5 판정 (epoch 2000 → 8000, seed별 차이 = seed 42 / 43 / 44)**

| 지표 | seed별 차이 | 판정 |
|---|---|---|
| C2ST | −0.020 / −0.022 / −0.024 | 3개 모두 하락 ✅ |
| MIA 전체 | +0.001 / +0.004 / +0.007 | 3개 모두 상승 ✅ |
| → | | **"학습이 진행될수록 fidelity는 좋아지고 MIA 위험은 커진다 (trade-off 관찰)"** — 단 MIA 변화는 한 점의 CI 폭보다 훨씬 작다 |
| MIA 연체 (기술) | +0.014 / +0.007 / +0.007 | 3개 모두 상승 |
| TSTR PR-AUC | 0.000 / −0.004 / −0.005 | seed 간 범위(0.005–0.007) 이내 → **차이 확인 안 됨** |

epoch 4000 → 8000: C2ST −0.004 / +0.003 / +0.003, MIA −0.002 / +0.001 / +0.001 → 방향이 일관되지 않다 (변화 없음).

class별 C2ST (seed 42, matched n = 4,899): 연체 full 0.603 → 0.588 → 0.589 → 0.589 (dep 0.048 → 0.039 → 0.043 → 0.044), 비연체 full 0.604 → 0.587 → 0.587 → 0.588 (dep 0.070 → 0.055 → 0.059 → 0.057). 두 class가 같이 움직인다.

### 4.2 B · DCR 필터 축 (best EMA pool, seed 42)

| q (제거 %) | 제거 기준 거리 | 합성 연체 비율 | C2ST (target 제외) | KS Compl. | wNMIS | TSTR PR-AUC | 유지율 | MIA 전체 | exact match |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | — | 20.3% | 0.647 | 0.985 | 0.989 | 0.545 | 97.0% | 0.528 [0.513, 0.542] | 27 |
| 5 | 0.0012 | 20.7% | 0.648 | 0.976 | 0.984 | 0.546 | 97.3% | 0.525 [0.510, 0.539] | 0 |
| 10 | 0.0017 | 21.0% | 0.656 | 0.966 | 0.979 | 0.549 | 97.7% | 0.519 [0.505, 0.533] | 0 |
| 25 | 0.0029 | 22.3% | 0.679 | 0.947 | 0.965 | 0.549 | 97.7% | **0.503** [0.489, 0.517] | 0 |
| 50 | 0.0056 | 24.6% | **0.738** | 0.919 | 0.944 | 0.543 | 96.6% | **0.494** [0.479, 0.509] | 0 |

Real 연체 비율 22.1%. 제거된 행의 연체 비율은 13.3% (q = 5) ~ 15.9% (q = 50)로 pool(20.3%)보다 낮다.

**§2.5 판정 (B-q0 대비)**

| 기준 | 결과 |
|---|---|
| MIA가 B-q0의 CI 하한(0.513)보다 낮음 | q = 5 (0.525) ❌ · q = 10 (0.519) ❌ · **q = 25 (0.503) ✅ · q = 50 (0.494) ✅** → "필터가 MIA를 낮춘다" (q ≥ 25) |
| 반대 방향 신호 (CI 상한 < 0.5) | 전체: 없음 (q = 50 상한 0.509). 비연체 q = 50은 상한 0.5005로 경계 |
| C2ST 변화 (seed 간 범위 0.005 기준) | q = 5 +0.001 (범위 이내) · q = 10 +0.009 · q = 25 +0.031 · q = 50 +0.091 → q ≥ 10에서 변화 있음 |
| PR-AUC 변화 (seed 간 범위 0.003 기준) | +0.001 · +0.004 · +0.004 · −0.002 → q = 10 · 25가 범위를 근소하게(0.0003 이하) 넘는 수준. 실질적 변화로 보지 않는다 |

### 4.3 class별 (질문 3)

| q | MIA 비연체 | MIA 연체 | 연체 − 비연체 | class별 C2ST full 비연체 / 연체 |
|---:|---|---|---|---|
| 0 | 0.519 [0.501, 0.535] | 0.563 [0.529, 0.593] | +0.044 [0.009, 0.080] | 0.588 / 0.588 |
| 5 | 0.513 [0.497, 0.529] | 0.567 [0.533, 0.598] | +0.054 [0.019, 0.089] | 0.595 / 0.595 |
| 10 | 0.506 [0.489, 0.522] | 0.565 [0.532, 0.594] | +0.059 [0.026, 0.095] | 0.604 / 0.598 |
| 25 | 0.490 [0.474, 0.506] | **0.548 [0.514, 0.578]** | +0.058 [0.022, 0.095] | 0.640 / 0.608 |
| 50 | 0.485 [0.469, 0.5005] | 0.528 [0.496, 0.559] | +0.043 [0.008, 0.081] | 0.726 / 0.648 |

- 연체 − 비연체 차이는 **모든 q에서 CI가 0을 넘는다** (A축도 15점 중 13점).
- class별 C2ST 분해 (q = 50): marg가 full과 거의 같아진다 (비연체 full 0.726 / marg 0.727, 연체 0.648 / 0.665). 즉 필터로 생긴 구분은 의존성이 아니라 **열별 분포 변화**에서 온다.
- DCR Overfitting Protection(SDMetrics)은 전 구간 0.993–0.999로 거의 변하지 않았다.

---

## 5. 관찰 · 해석

**관찰** (수치로 확인된 것)
1. **Utility는 두 손잡이 어디에서도 의미 있게 움직이지 않았다.** 20개 점의 TSTR PR-AUC는 0.538–0.556 (유지율 95.7–98.9%)이고, 점 사이 차이는 샘플링 seed 간 범위와 같은 크기다. 그래서 privacy–utility 평면에서는 곡선이 수평선에 가깝다 (`fig1`).
2. **학습 진행 축에서는 epoch 2000 → 4000 사이에만 변화가 있다.** C2ST는 0.669 → 0.647로 내려가고 MIA는 0.524 → 0.528로 오른다 (사전 기준 충족, seed 3개 모두 같은 방향). epoch 4000 이후는 C2ST · MIA 모두 변화가 없다.
3. 그 MIA 변화(+0.001 ~ +0.007)는 한 점의 bootstrap CI 폭(± 0.014)보다 훨씬 작다. 같은 seed끼리 비교한 방향의 일관성으로만 보이는 크기다.
4. **가장 이른 checkpoint(epoch 2000)에서도 MIA는 이미 0.524 (연체 0.554)다.** 전체 MIA의 CI 하한은 15개 A점 모두 0.5보다 크다.
5. **DCR 필터는 전체 MIA를 0.5 근처로 낮춘다** (q = 25: 0.503, q = 50: 0.494). exact match는 q = 5부터 0이 된다.
6. **그 대가는 fidelity다.** q = 25에서 C2ST 0.647 → 0.679, KS Complement 0.985 → 0.947. q = 50에서 C2ST 0.738, KS 0.919, wNMIS 0.944.
7. **필터는 비연체의 member 신호만 지운다.** q = 25에서 비연체 MIA는 0.490으로 내려가지만 연체는 0.548 [0.514, 0.578]로 CI 하한이 0.5 위에 남는다. 전체 0.503은 0.5 아래로 내려간 비연체와 그대로인 연체가 합쳐진 값이다. 연체가 내려가는 것은 q = 50에서다 (0.528, CI가 0.5 포함).
8. 필터는 비연체 행을 더 많이 제거한다 (제거된 행의 연체 비율 13–16% vs pool 20.3%). 그래서 합성 연체 비율이 20.3% → 24.6%로 오르고, class별 C2ST도 비연체 쪽이 더 나빠진다 (q = 50: 0.726 vs 0.648).
9. SDMetrics DCR Overfitting Protection은 0.993–0.999로 어느 손잡이에도 반응하지 않았다.

**해석** (추정 — 단정하지 않음)
- **이 데이터 · 모델에서 trade-off는 privacy–utility가 아니라 privacy–fidelity 사이에 있다.** TSTR PR-AUC는 C2ST가 0.647에서 0.738까지 나빠져도 유지됐다. XGBoost의 연체 예측이 필터로 깨지는 세부 구조(열별 분포의 조밀한 영역)에 의존하지 않기 때문일 수 있다. 다만 Test가 3,000행이라 PR-AUC의 분해능이 낮아, utility 차이가 "없다"기보다 "이 크기의 평가로는 보이지 않는다"에 가깝다.
- 학습 진행 축의 움직임이 작은 것은 이 모델이 epoch 2000에서 이미 거의 수렴했기 때문으로 보인다 (checkpoint 간격이 2,000 epoch이라 그 이전 구간을 볼 수 없다). **EXP-013에서 본 모델 간 방향(fidelity가 좋을수록 MIA가 높음)과 같은 방향이 한 모델 안에서도 나타났지만, 크기가 매우 작아 이것만으로 trade-off를 주장하기는 어렵다.** 더 이른 checkpoint가 있어야 곡선의 기울기를 볼 수 있다.
- **필터가 연체에 듣지 않는 이유**로 가능한 설명: 연체 레코드는 서로 멀어서(EXP-013: 가장 가까운 합성 행까지 거리가 비연체의 약 1.8배) 전체 기준으로 "가장 가까운 q%"를 자르면 대부분 비연체가 잘린다. 연체 member 근처의 합성 행은 절대 거리로는 멀기 때문에 남는다. class마다 거리 척도가 다른데 하나의 기준을 쓴 결과로 보인다. class별로 따로 자르는 필터는 시험하지 않았다.
- 관찰 7은 **EXP-013의 결론(전체 privacy 숫자가 class별 위험을 가린다)을 방어 쪽에서 다시 보여 준다**: 전체 MIA만 보고 q = 25를 "충분하다"고 판단하면 연체 class의 위험은 그대로 남는다.
- 설계에서 밝힌 대로(§2.5) 이 필터는 같은 거리를 쓰는 이 공격에 맞춰진 방어다. 비연체 MIA가 0.5 아래로 내려가는 것(0.485)은 member 근처가 비워졌다는 흔적일 수 있고, 다른 공격에서는 그 자체가 신호가 될 수 있다. 보호로 일반화하지 않는다.
- SDMetrics DCR 점수가 움직이지 않는 것은 이 지표가 class를 합친 비율(Train에 더 가까운 합성 행 비율 < 50%이면 만점 근처)이라 둔감하기 때문으로 보인다. 곡선의 privacy 축으로는 쓸 수 없었다.

---

## 6. 한계 · 이슈

- **Non-member control은 전용 Privacy Holdout이 아니다** (Utility에 쓴 Test 재사용).
- 학습 1회. checkpoint 간 차이에는 학습 경로의 우연이 섞여 있다 (샘플링 seed 3개는 샘플링 변동만 잡는다).
- 학습 진행 축은 non-EMA 가중치다. 실제 배포에 쓰는 best EMA와 다를 수 있다.
- 공격이 DCR 최근접 한 종류이고, 필터가 같은 거리를 쓴다 (§2.5 주의).
- Test가 3,000행(연체 664)이라 PR-AUC · class별 MIA의 분해능이 낮다.
- 학습 진행 축은 저장된 checkpoint 간격(2,000 epoch)에 묶여 있다. 변화가 있었던 epoch 2000 이전 구간을 볼 수 없다.
- 같은 seed의 샘플은 checkpoint 사이에서 서로 매우 비슷하다 (같은 noise에서 출발). seed 3개는 독립 표본이 아니라 짝지은 비교로 읽어야 한다.
- B축은 seed 1개다. `B-q00` = `A-best-s42` = 기존 공식 샘플이라 세 점은 독립이 아니다.
- 그림 2개는 스크립트로 생성했으나 도구 문제로 **눈으로 확인하지 못했다** (라벨 겹침 등 미확인).

---

## 7. 다음 단계 (TODO)

- [x] 샘플링 · 평가 · 결과 기록 (2026-09-30)
- [ ] 그림 눈으로 확인
- [ ] (후보) class별로 따로 자르는 DCR 필터 — 연체 MIA가 내려가는지, 연체 fidelity 비용은 얼마인지
- [ ] (후보) epoch 2000 이전 checkpoint를 남기는 재학습 — 학습 진행 축의 기울기 확인 (재학습이 필요하므로 팀과 상의)
- [ ] (후보) 다른 MIA 공격으로 필터 효과 확인 (필터와 같은 거리를 쓰지 않는 공격)
- [ ] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md`에 추가

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 샘플링 42 · 43 · 44 (A), 42 (B pool) · 평가 42 (기존 스크립트 고정값) |
| 결과 위치 | `results/curve/default_credit/tabdiff/` |
| 실행 명령 | `CUDA_VISIBLE_DEVICES=2 python scripts/run_exp016_curve.py sample` → `… filter` → `… evaluate [--points …]` → `bash scripts/run_exp016_class_c2st.sh 4899 5` → `… aggregate` → `python scripts/plot_exp016_curve.py` (로그 `logs/exp016_*.log`) |
| 합성 데이터 | `data/synthetic/default_credit/curve/` (점마다 `.csv` + 샘플링 메타데이터 `.json`, SHA-256 포함) |
| 체크포인트 | `TabDiff/tabdiff/ckpt/default_credit_main/default_credit_main_baseline/` — `model_{2000,4000,6000,8000}.pt`, `best_ema_model_1.6069_6301.pt` |
| Privacy 설정 | 기존과 동일: MIA bootstrap 1,000회, DCR subsample 1,000 × 20회 (class별 600 × 20회), control = Test 2,994행 |
| 환경 | conda env `tabdiff` (샘플링 · 평가: torch 2.0.1, sdmetrics 0.31.1), `tabpc` (class별 C2ST 분해 · 그림: matplotlib 3.10.9) |
