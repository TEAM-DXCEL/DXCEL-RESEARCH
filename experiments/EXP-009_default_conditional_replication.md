# EXP-009 · default_credit — 조건부 fidelity 외부 재현 (UCI Default + TabPC)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-26 ~ (진행 중) |
| **상태** | 🟡 진행 중 |
| **데이터셋** | UCI Default (실제 카드 고객 데이터) — Real Train 24,300 rows (연체 22.12%) vs TabPC Synthetic 24,300 rows (연체 22.10%), EXP-008 |
| **생성 모델** | 새로 학습하지 않음 — EXP-008의 TabPC 합성 데이터를 재사용 |
| **평가 모델** | 없음 (분포 비교 + permutation 검정) |
| **평가 축** | Fidelity (조건부 구조) |
| **한 줄 결론** | 사전 고정한 D2 판정 기준 3개를 **모두 충족 → 조건부 mismatch가 재현됐다.** 연체 group excess D 중앙값 0.096 (비연체 0.056, Z 없음 0.080), primary 6개 모두 BH 유의. 다만 Z에 의한 증폭은 Sparkov보다 약하고 (Z 없음 대비 ×1.2 vs ×2.2), 가장 큰 부분은 이미 **Z 없는 `P(LIMIT_BAL | 연체)`에 있다** (excess D 0.080 vs 비연체 0.012). 전체 `LIMIT_BAL` marginal KS Complement는 0.990이었다 |

---

## 1. 왜 했나

EXP-003 · 004 (Sparkov + TabDiff)에서 marginal fidelity는 높았지만 `P(amt | Fraud, category)`에서 큰 차이가 났다. 그런데 그 결과는 **시뮬레이션 데이터 1개 · 생성 모델 1개**에서 나왔고, fraud가 희소(0.58%)하며 Synthetic이 fraud를 1.72배 과대 생성했다.

> 질문: **실제 금융 데이터(UCI Default)와 다른 생성 모델(TabPC)**에서도, 높은 marginal fidelity 뒤에 target 조건부 mismatch가 숨어 있는가?

이 조합은 앞선 실험보다 조건이 깔끔하다. target이 흔하고(22%) Real/Synthetic 연체 비율이 사실상 같다(차이 0.02%p). 그래서 여기서도 mismatch가 나오면 "희소 class라서" 또는 "target 비율을 잘못 생성해서"라는 설명이 약해진다. 반대로 mismatch가 거의 없으면 Sparkov + TabDiff의 현상이 일반적이지 않다는 뜻이 된다.

| 이전 실험의 한계 / 질문 | 이번 실험에서의 대응 |
|---|---|
| 시뮬레이션 데이터 1개 (Sparkov) | 실제 데이터 (UCI Default) |
| 생성 모델 1개 (TabDiff) | TabPC |
| fraud 희소 + 1.72배 과대 생성 | target 22%, 비율 차이 0.02%p |
| EXP-004의 Z 없는 기준선은 사후 분석이었음 | **이번에는 사전 고정** |

---

## 2. 설정 한눈에 보기 (사전 고정 — Synthetic과의 조건부 비교를 보기 전에 확정)

### 2.1 데이터

| 비교 대상 | 파일 | Rows | 연체 |
|---|---|---:|---:|
| Real (TabPC gradient 학습분) | `data/processed/default_credit/train.csv` | 24,300 | 5,375 (22.12%) |
| Synthetic | `data/synthetic/default_credit/tabpc_main_best_24300.csv` | 24,300 | 5,370 (22.10%) |

- Validation · Test는 읽지 않는다.
- **이름 대응**: 스크립트 출력의 group `fraud` = 연체(target 1), `normal` = 비연체(target 0). 코드를 바꾸지 않고 EXP-004 도구를 그대로 쓰기 위해서다.

### 2.2 조합 (5개 고정 · 결과를 본 뒤 추가하거나 빼지 않음)

| ID | X (수치형) | Z | Z 값 (Real 연체 n 최소) | 역할 |
|---|---|---|---|---|
| D1 | `LIMIT_BAL` | `EDUCATION` | 7개 (0: 0건 · 4: 4건 · 5: 15건 · 6: 6건 → primary 제외 예상) | 고객 집단 조건에서 한도 구조 |
| **D2** | **`LIMIT_BAL`** | **`PAY_0`** | 11개 (≥ 4는 n < 50 예상) | **Primary**: task와 직접 관련된 금액 × 상환 상태 |
| D3 | `PAY_AMT1` | `PAY_0` | 〃 | 실제 상환 행동 구조 |
| D4 | `BILL_AMT1` | `PAY_0` | 〃 | 청구액 구조 (음수 481행 허용) |
| D5 | `AGE` | `MARRIAGE` | 4개 (0: 5건 → 제외 예상) | task와 덜 직접적인 대조군 |

- 드문 Z 값은 **원래 값 그대로** 두고 n ≥ 50 규칙으로 primary에서만 뺀다. 결과를 본 뒤 값을 합치지 않는다.

### 2.3 지표 (EXP-004와 동일)

| 지표 | 정의 |
|---|---|
| D | Real vs Synthetic KS 통계량 (subgroup = (조합, Z 값, group)) |
| excess D | D − mean(permutation null D), Real/Synthetic 표본 크기 유지, B = 10,000 |
| p_perm | (1 + #{null D ≥ D}) / (1 + B) |
| p_BH (primary) | primary subgroup, group별로 5개 조합 전체를 한 family로 묶은 BH-FDR |
| 참고 | KS Complement, Wasserstein, 분위수 차이, bootstrap 1,000회 CI |

### 2.4 Z 없는 기준선 (사전 고정)

X ∈ {`LIMIT_BAL`, `PAY_AMT1`, `BILL_AMT1`, `AGE`}에 대해 `P(X | 연체)`, `P(X | 비연체)`의 excess D (B = 10,000). 조합의 excess D를 이 값과 비교한다.

### 2.5 요약 · 판정 규칙 (사전 고정)

- Primary subgroup: Real n ≥ 50 **그리고** Synthetic n ≥ 50. 모든 subgroup은 파일에 저장한다.
- 조합 × group마다 **주 요약값 = primary subgroup excess D 중앙값**. 보조: Real n 가중 평균, BH 유의 비율.
- **D2에서 "조건부 mismatch가 재현됐다"고 보고하는 기준** (세 가지를 모두 만족):
  1. 연체 group의 excess D 중앙값 > 비연체 group의 excess D 중앙값
  2. 연체 group의 excess D 중앙값 > Z 없는 `P(LIMIT_BAL | 연체)`의 excess D
  3. 연체 group primary subgroup의 절반 이상이 p_BH < 0.05
- 하나라도 만족하지 않으면 "이 데이터 · 모델에서 EXP-004 S1 같은 조건부 mismatch는 재현되지 않았다"고 보고한다. D1, D3–D5는 같은 기준으로 기술만 하고 판정의 근거로 쓰지 않는다.
- 참고 비교값 (EXP-004 S1, Sparkov + TabDiff): fraud 0.272 · normal 0.021 · Z 없음 0.123.

### 2.6 위험 구조 (D2만)

- EXP-003 방식: `P(연체 | LIMIT_BAL 구간, PAY_0)`, fraud-rate lift, `P(PAY_0, 구간 | class)` TVD / JSD
- 구간: Real `LIMIT_BAL` 분위수 0.5 / 0.75 / 0.9 / 0.95 (global, EXP-003과 같은 수준. Real 경계가 겹치지 않음을 확인함) + PAY_0별 Real 분위수 (보조)
- 셀 기준: Real · Synthetic 전체 행 수 ≥ 100이면 `ok`. bootstrap 1,000회
- 이 결과는 D2 판정(§2.5)에 쓰지 않고 기술만 한다.

### 2.7 실행

- `scripts/run_conditional_screening_exp009.sh` — D1–D5 screening, Z 없는 기준선, 집계, D2 위험 구조
- `evaluate_amount_fraud_structure.py`에 `--allow-negative-amount` 추가 (D4용, 기본 동작은 그대로)
- seed 42, CPU만 사용

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-26 | 사전 확인 (Real만): Z별 연체 표본 수, 수치형 음수 · 고유값 수, `LIMIT_BAL` 분위수 경계 중복 여부 | (임시 확인) | — | ✅ |
| 2026-09-26 | 설계 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-26 | `--allow-negative-amount` 추가, 실행 스크립트 작성. smoke test는 **에러 여부만** 확인 (출력은 보지 않음). EXP-001 재현 확인 (CSV 동일) | `evaluate_amount_fraud_structure.py`, `run_conditional_screening_exp009.sh` | — | ✅ |
| 2026-09-26 | 본 실행: D1–D5 · Z 없는 기준선 · 집계 · D2 위험 구조 (수 분) | `run_conditional_screening_exp009.sh 8` | `results/fidelity/default_credit/conditional_screening/`, `results/fidelity/default_credit/limit_bal_pay0_structure/` | ✅ |

---

## 4. 결과

> 출처: `results/fidelity/default_credit/conditional_screening/summary/` (`screening_contrast.csv`, `screening_summary.csv`, `screening_all_subgroups.csv`), `results/fidelity/default_credit/conditional_screening/no_z_baseline/no_z_excess_d.csv`, `results/fidelity/default_credit/limit_bal_pay0_structure/`
> excess D ↓. "BH 유의" = p_BH(primary) < 0.05. 연체 = 스크립트의 `fraud`, 비연체 = `normal`.

### 4.1 D2 판정 (사전 고정 기준 §2.5)

| 기준 | 값 | 충족 |
|---|---|:---:|
| 1. 연체 excess D 중앙값 > 비연체 | 0.096 > 0.056 | ✅ |
| 2. 연체 excess D 중앙값 > Z 없는 `P(LIMIT_BAL \| 연체)` | 0.096 > 0.080 | ✅ |
| 3. 연체 primary subgroup의 절반 이상 BH 유의 | 6 / 6 | ✅ |

→ **"조건부 mismatch가 재현됐다"** (§2.5 규칙).

### 4.2 Screening 요약 (primary subgroup excess D 중앙값)

| ID | X × Z | 연체 (primary 수) | 비연체 (primary 수) | 연체 − 비연체 | Z 없는 기준선: 연체 / 비연체 | 연체 BH 유의 |
|---|---|---:|---:|---:|---|---:|
| D1 | LIMIT_BAL × EDUCATION | 0.072 (3) | −0.001 (5) | +0.073 | 0.080 / 0.012 | 3 / 3 |
| **D2** | **LIMIT_BAL × PAY_0** | **0.096** (6) | 0.056 (6) | +0.040 | **0.080** / 0.012 | 6 / 6 |
| D3 | PAY_AMT1 × PAY_0 | 0.146 (6) | 0.085 (6) | +0.061 | 0.107 / 0.026 | 6 / 6 |
| D4 | BILL_AMT1 × PAY_0 | 0.129 (6) | 0.077 (6) | +0.051 | 0.027 / 0.008 | 6 / 6 |
| D5 | AGE × MARRIAGE | 0.009 (3) | −0.003 (3) | +0.012 | 0.014 / −0.003 | 1 / 3 |

참고 (EXP-004, Sparkov + TabDiff): S1 amt × category 연체(fraud) 0.272 · 비연체 0.021 · Z 없음 0.123.

### 4.3 D2 subgroup (primary, PAY_0 = −2 ~ 3)

| PAY_0 | 연체 Real n | 연체 excess D | 연체 중앙값 차이 (Syn − Real) | 비연체 Real n | 비연체 excess D |
|---:|---:|---:|---:|---:|---:|
| −2 | 297 | **0.202** | −70,000 | 1,969 | **0.165** |
| −1 | 759 | 0.076 | +30,000 | 3,828 | 0.045 |
| 0 | 1,522 | 0.107 | +30,000 | 10,369 | 0.002 (BH 유의 아님) |
| 1 | 1,035 | 0.086 | +50,000 | 1,987 | 0.021 |
| 2 | 1,501 | 0.072 | +10,000 | 673 | 0.068 |
| 3 | 190 | 0.146 | +30,000 | 58 | 0.137 |

PAY_0 ≥ 4는 n < 50이라 primary에서 제외 (파일에는 저장).

### 4.4 D2 위험 구조 (`results/fidelity/default_credit/limit_bal_pay0_structure/`, 기술용)

| 항목 | 값 |
|---|---|
| 연체 비율 Real → Synthetic | 22.12% → 22.10% |
| `P(연체 \| PAY_0)` (PAY_0별, 금액 구간 무시) | PAY_0 −2 ~ 3에서 Real과 거의 같음 (예: PAY_0 = 2: 69.0% → 70.3%) |
| `P(LIMIT_BAL \| class)` 중앙값 Real → Synthetic | 연체 90,000 → **120,000** · 비연체 150,000 → 150,000 |
| `P(PAY_0, 구간 \| class)` TVD | **연체 0.124** [0.111, 0.145] · 비연체 0.048 [0.044, 0.061] |
| ok 셀 (전체 행 ≥ 100) | 21 / 77, 그중 lift gap CI가 0을 포함하지 않는 셀 11 |
| lift 차이가 큰 셀 | PAY_0 = −1 · 한도 $360k–430k: 연체율 4.1% → 21.8%. PAY_0 = 0 · $430k 초과: 5.4% → 10.9%. PAY_0 = −1 · $140k 이하: 23.2% → 16.3% |
| Real 연체 0건 셀에 생성된 Synthetic 연체 비율 | 0.04% |

---

## 5. 관찰 · 해석

**관찰** (수치로 확인된 것)
1. **D2 판정 기준을 모두 충족했다** (§4.1). 연체 group의 `P(LIMIT_BAL | 연체, PAY_0)` 차이는 표본 크기를 감안해도 크고, primary 6개 모두 유의하다.
2. **가장 큰 차이는 Z 없이도 이미 있다.** Z 없는 `P(LIMIT_BAL | 연체)`의 excess D는 0.080으로, 비연체(0.012)의 약 7배다. Synthetic의 연체자는 한도가 더 높다 (중앙값 90,000 → 120,000). 그런데 전체 `LIMIT_BAL`의 KS Complement는 0.990이었다 (EXP-008).
3. **PAY_0로 조건을 걸면 차이가 조금 더 커진다** (0.080 → 0.096, ×1.2). Sparkov + TabDiff의 category 조건(×2.2)보다 증폭이 약하다.
4. **비연체 group에서도 PAY_0 조건부 차이가 나타난다** (중앙값 0.056, Z 없음 0.012). 특히 PAY_0 = −2 (연체 0.202 · 비연체 0.165)와 PAY_0 = 3에서 두 class 모두 크다. Sparkov에서는 정상 group이 거의 보존됐던 것과 다르다.
5. **PAY_0로 조건을 건 금액 변수 세 개(D2–D4)는 모두 같은 방향**이다 (연체 0.096–0.146 > 비연체 0.056–0.085). 특히 D4 `BILL_AMT1`은 Z 없이 0.027이던 것이 PAY_0 조건에서 0.129가 된다.
6. **대조군 D5 (`AGE` × `MARRIAGE`)는 차이가 작다** (연체 0.009). D1 (`EDUCATION` 조건)은 Z 없는 수준(0.080)보다 크지 않다 (0.072).
7. **1차 위험 구조는 잘 보존된다.** `P(연체 | PAY_0)`는 Real과 거의 같다. 그러나 한도 구간까지 나누면 lift 차이가 유의한 셀이 11개 있다 (예: 상환 양호 · 고한도 셀에서 Synthetic 연체율이 더 높음).

**해석** (추정 — 단정하지 않음)
- **"높은 marginal fidelity 뒤에 target 조건부 mismatch가 숨는다"는 현상은 실제 데이터 + TabPC에서도 재현됐다.** 연체 비율이 거의 정확히 맞고 class가 희소하지 않은데도 나타나므로, Sparkov에서의 "희소 class" · "target 비율 과대 생성"만으로는 설명되지 않는다.
- 다만 **양상은 다르다.** Sparkov + TabDiff는 "특정 Z(category)에서 크게 증폭"되는 모습이었고, UCI + TabPC는 "class 조건부 분포 자체의 차이가 크고, PAY_0 조건이 이를 조금 더 키우며, 비연체 쪽에도 차이가 있다"는 모습이다. 데이터 · 모델 조합에 따라 어느 수준의 조건부 구조가 깨지는지가 다를 수 있다.
- PAY_0는 target과 강하게 연관된 변수라, PAY_0 조건 아래의 금액 구조는 연체 예측에 중요한 정보일 가능성이 있다. 그러나 EXP-008의 Utility 유지율은 97.4%로 높았다. 이 차이가 어떤 셀의 예측에 영향을 주는지는 확인하지 않았다 (EXP-006 방식 연결은 하지 않음).
- EXP-008의 C2ST 0.825가 이 조건부 차이에서 오는지는 확인하지 않았다.

---

## 6. 한계 · 이슈

- **Real 기준이 작다** (24,300행). 연체 subgroup은 수십–수천 행이라 permutation null이 필수다.
- `LIMIT_BAL`은 고유값이 81개인 계단형 변수다. KS · permutation 구현은 tie를 정확히 처리하지만, 연속 변수보다 분포 차이가 계단 위치에 민감할 수 있다.
- `PAY_0`는 target과 매우 강하게 연관된다 (Real 연체율 13% (0) ~ 69% (2)). D2 · D3 · D4는 모두 같은 Z라 서로 독립적인 증거가 아니다.
- 생성 1회 (EXP-008). EXP-004와 마찬가지로 데이터 · 모델 한 조합의 결과다.

---

## 7. 다음 단계 (TODO)

- [ ] 다른 seed · 모델로 재현 (예: 같은 UCI Default에 TabDiff)
- [ ] (선택) EXP-008 C2ST의 feature importance로 조건부 차이와의 관계 확인
- [ ] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md`에 추가

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 42 |
| 입력 | EXP-008 §8의 train · synthetic (SHA256 동일) |
| 결과 위치 | `results/fidelity/default_credit/conditional_screening/` |
| 환경 | conda env `tabdiff` · Python 3.10.19 · pandas 2.3.3 · numpy 1.26.4 · scipy 1.15.3 |
