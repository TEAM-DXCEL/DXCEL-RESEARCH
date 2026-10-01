# EXP-011 · default_credit — 조건부 구조 손상과 TSTR 미탐의 셀 단위 연관 (UCI Default + TabPC)

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-26 ~ (진행 중) |
| **상태** | 🟡 진행 중 |
| **데이터셋** | EXP-008 분할 — Real Train 24,300 · Synthetic 24,300 · Test 3,000 (연체 664) |
| **생성 모델** | 새로 학습하지 않음 — EXP-008의 TabPC 합성 데이터 |
| **평가 모델** | EXP-008의 XGBoost TRTR / TSTR 예측을 그대로 사용 (재학습 없음) |
| **평가 축** | Fidelity × Utility 연결 |
| **한 줄 결론** | **primary 연관은 확인되지 않았다** (ρ(LiftLoss, ΔFNR) = 0.143, 단측 p = 0.39, 6셀). eligible 셀이 최소 기준인 6개뿐이고 모두 저한도 구간이며, EXP-009에서 lift 차이가 컸던 고한도 셀은 Test 연체가 부족해 빠졌다. secondary Δ평균 확률은 같은 방향으로 강했다 (ρ = 0.886, p = 0.018) — EXP-006과 같은 양상 |

---

## 1. 왜 했나

EXP-006(Sparkov + TabDiff)은 "Synthetic에서 위험이 과소 표현된 셀에서 TSTR이 더 많이 놓친다"는 약한 연관(사전 고정 p = 0.049)과, 같은 FPR에서 더 뚜렷한 셀별 신호(사후, ρ = 0.726)를 보였다. EXP-009는 UCI + TabPC에서도 `LIMIT_BAL × PAY_0` 조건부 mismatch가 재현됨을 보였다.

> 질문: UCI + TabPC에서도 LiftLoss가 큰 (PAY_0 × 한도 구간) 셀일수록 TSTR이 TRTR보다 연체를 더 많이 놓치는가?

EXP-006의 사후 분석에서 배운 것(운영점 차이, FNR 포화)을 이번에는 **처음부터 설계에 반영**한다.

---

## 2. 설정 한눈에 보기 (사전 고정 — 셀별 Test 결과를 보기 전에 확정)

### 2.1 입력

| 항목 | 파일 | 비고 |
|---|---|---|
| Test | `data/processed/default_credit/test.csv` (3,000, 연체 664) | |
| TRTR / TSTR 예측 | `results/utility/default_credit/tabpc_main/test_predictions.csv` (EXP-008) | 한 파일에 두 모델. 행 순서가 Test와 같고 prediction = (probability ≥ 0.5)인지 확인한 뒤 연관 분석 형식으로 변환만 한다 |
| Fidelity | EXP-009 `results/fidelity/default_credit/limit_bal_pay0_structure/` | LiftLoss, ShareLoss (새로 계산하지 않음) |

### 2.2 셀과 변수

- 셀 = `PAY_0` × Real `LIMIT_BAL` global 구간 (EXP-009 §2.6, 분위수 0.5 / 0.75 / 0.9 / 0.95). Test 행에도 같은 Real 경계를 적용한다.
- **Eligible**: Test 연체 n ≥ 30 **그리고** EXP-009 `cell_status == ok`
- LiftLoss = Lift_Real − Lift_Syn. ΔFNR = FNR_TSTR − FNR_TRTR (셀의 Test 연체 행)

### 2.3 분석

| 구분 | 내용 | 이유 |
|---|---|---|
| **Primary** | Spearman ρ(LiftLoss, **ΔFNR at threshold 0.5**), 예상 방향 + | threshold 0.5에서 두 모델의 전체 오탐이 이미 비슷하다 (EXP-008 precision · recall로 약 103 vs 104건). 그래서 Test를 calibration에 쓰지 않는 원래 지표를 primary로 둔다 |
| Secondary 1 | 같은 FPR 운영점 ΔFNR (EXP-006 §2.7 방식: Test 정상 행 절반으로 TSTR threshold 맞춤) | 운영점 차이 확인. Test 정상 일부를 calibration에 쓰므로 최종 성능 평가로 해석하지 않는다 |
| Secondary 2 | Spearman ρ(LiftLoss, Δ평균 확률) | threshold 없는 지표 (EXP-006에서 셀 AUC는 포화 문제가 있어 쓰지 않는다) |
| 유의성 · 불확실성 | cell-label permutation 10,000회 (단측 + · 양측), paired bootstrap 10,000회, seed 42 | EXP-006과 동일 |
| 셀 수가 적을 때 | eligible 셀이 **6개 미만**이면 연관 검정을 하지 않고 셀별 표만 보고한다 | Test 연체가 664건뿐이라 셀 수가 적을 수 있음 |

- 스크립트가 함께 내는 다른 행(\|LiftLoss\|, ShareLoss, ΔAUC)은 저장만 하고 해석하지 않는다.

### 2.4 해석 규칙

- primary 단측 p < 0.05 **그리고** bootstrap CI 하한 > 0 → "LiftLoss가 큰 셀일수록 TSTR의 미탐 증가가 크다"는 **연관**을 보고한다 (인과 아님).
- 아니면 "이 설정에서 셀 단위 연관은 확인되지 않았다". 셀이 적으므로 **연관이 없다는 증거로 쓰지 않는다**.
- secondary는 primary와 같은 방향일 때 보조 근거로만 쓴다.

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 2026-09-26 | 설계 사전 고정 (이 문서 §2) | — | — | ✅ |
| 2026-09-26 | 예측 형식 변환 (행 순서 = Test, prediction = (p ≥ 0.5) 확인), `--min-eligible-cells` 옵션 추가 (EXP-006 primary 결과 그대로 재현 확인) | `convert_default_utility_predictions.py`, `evaluate_fidelity_utility_linkage.py` | `results/utility/default_credit/tabpc_main/linkage_inputs/` | ✅ |
| 2026-09-26 | 본 분석: primary · secondary 1 · secondary 2 | `run_utility_linkage_exp011.sh` | `results/linkage/default_credit/lift_loss_vs_fnr/` | ✅ |

---

## 4. 결과

> 출처: `results/linkage/default_credit/lift_loss_vs_fnr/` (primary), `…/secondary_fpr_matched/`, `…/secondary_threshold_free/` — 각 `linkage_results.csv`, `cells_all.csv`

### 4.1 Coverage

| 항목 | 값 |
|---|---:|
| Test 연체 | 664 |
| Eligible 셀 (Test 연체 ≥ 30 · EXP-009 ok) / 전체 | **6 / 55** (최소 기준 6) |
| Eligible 셀의 Test 연체 | 433 (65%) |
| 전체 FNR TRTR / TSTR (0.5) | 0.643 / 0.652 |
| 같은 FPR 맞춤: TSTR threshold · evaluation FPR TRTR / TSTR | 0.497 · 4.45% / 4.71% |

### 4.2 연관 (6셀)

| 분석 | Utility | Spearman ρ | 단측 p | bootstrap 95% CI |
|---|---|---:|---:|---|
| **Primary** | ΔFNR (0.5) | **0.143** | **0.395** | [−0.577, 0.783] |
| Secondary 1 | ΔFNR (같은 FPR) | 0.143 | 0.395 | [−0.609, 0.771] |
| Secondary 2 | Δ평균 확률 | **0.886** | **0.018** | [0.371, 0.943] |

### 4.3 Eligible 셀

| PAY_0 | 한도 구간 | Test 연체 | Lift Real → Syn | LiftLoss | FNR TRTR → TSTR | ΔFNR | 평균 확률 TRTR → TSTR |
|---:|---|---:|---|---:|---|---:|---|
| −1 | B01 (≤ 140k) | 50 | 1.05 → 0.74 | 0.31 | 0.960 → 0.940 | −0.020 | 0.297 → 0.238 |
| 1 | B01 | 54 | 1.80 → 1.65 | 0.15 | 0.648 → 0.704 | +0.056 | 0.429 → 0.417 |
| 0 | B01 | 133 | 0.74 → 0.62 | 0.12 | 0.977 → 1.000 | +0.023 | 0.214 → 0.174 |
| −1 | B02 (140k–240k) | 37 | 0.72 → 0.77 | −0.05 | 1.000 → 0.973 | −0.027 | 0.193 → 0.198 |
| 2 | B01 | 129 | 3.15 → 3.23 | −0.08 | 0.016 → 0.023 | +0.008 | 0.715 → 0.714 |
| 0 | B02 | 30 | 0.40 → 0.48 | −0.08 | 1.000 → 1.000 | 0.000 | 0.114 → 0.131 |

---

## 5. 관찰 · 해석

**관찰**
1. **primary 연관은 확인되지 않았다** (ρ = 0.143, p = 0.395). 같은 FPR로 맞춰도 같다 (threshold 0.497, 운영점이 원래 거의 같았음).
2. **eligible 셀이 설계상 약한 곳에 몰렸다.** 6셀 모두 저한도(B01 · B02)이고 LiftLoss 범위가 −0.08 ~ 0.31로 좁다. EXP-009에서 lift 차이가 컸던 고한도 셀(예: PAY_0 = −1 · $360k–430k)은 Test 연체가 30건 미만이라 빠졌다.
3. **6셀 중 3셀은 두 모델 모두 FNR ≈ 1** (저위험 PAY_0 · 저한도). EXP-006과 같은 FNR 포화다.
4. **Δ평균 확률은 LiftLoss와 강하게 같은 방향이다** (ρ = 0.886, p = 0.018). LiftLoss가 가장 큰 셀(PAY_0 = −1 · B01)에서 TSTR 확률이 0.297 → 0.238로 가장 많이 내려갔다.

**해석** (추정)
- 사전 규칙(§2.4)에 따라 **"이 설정에서 셀 단위 연관은 확인되지 않았다"**고 보고한다. 셀 6개 · 좁은 LiftLoss 범위 · FNR 포화 때문에 검정력이 매우 낮아, 연관이 없다는 증거로 쓰지 않는다.
- secondary 2는 EXP-006의 사후 결과(Δ평균 확률 ρ = 0.70)와 같은 양상이다. 두 데이터 · 모델 조합 모두에서 **"위험이 과소 표현된 셀에서 TSTR이 실제 positive에 주는 확률이 낮아진다"**는 방향이 보였다. 다만 둘 다 셀 수가 적고, 여기서는 secondary이므로 보조 근거로만 둔다.
- UCI Test(3,000행)로는 EXP-009의 고한도 셀 차이를 Utility와 연결할 수 없다. 더 큰 평가 데이터가 필요하다.

---

## 6. 한계 · 이슈

- **Test가 작다** (연체 664건). eligible 셀이 적고 검정력이 낮다.
- PAY_0는 연체와 강하게 연관된 변수라, 셀마다 기본 FNR 수준이 크게 다를 수 있다 (저위험 셀은 FNR이 1에 가까울 수 있음).
- LiftLoss는 EXP-009 점추정값이고 그 불확실성은 CI에 반영되지 않는다.
- 생성 1회 · 분류기 1회.

---

## 7. 다음 단계 (TODO)

- [ ] 결과 검토 후 상태를 ✅로 바꾸고 `experiments/README.md`에 추가

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 42 (permutation · bootstrap · FPR calibration 분할) |
| 결과 위치 | `results/linkage/default_credit/lift_loss_vs_fnr/` (+ `secondary_fpr_matched/`, `secondary_threshold_free/`), 변환된 예측 `results/utility/default_credit/tabpc_main/linkage_inputs/` |
| 실행 명령 | `bash scripts/run_utility_linkage_exp011.sh` (CPU) |
| 환경 | conda env `tabdiff` |
