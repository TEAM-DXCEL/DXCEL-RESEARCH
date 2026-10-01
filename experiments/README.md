# 실험 기록 (Experiment Log)

**연구 주제**: TabDiff로 신용카드 사기 탐지(tabular) 데이터를 합성하고, 합성 데이터를 **Fidelity(얼마나 닮았나) · Utility(쓸모 있나) · Privacy(원본이 새어 나가나)** 세 축으로 평가한다.

> 이 폴더는 실험 1건당 문서 1개로 기록한다. 새 실험은 [TEMPLATE.md](TEMPLATE.md)를 복사해서 `EXP-XXX_<짧은이름>.md`로 만든다.

---

## 1. 실험 목록

| ID | 기간 | 상태 | 데이터셋 | 규모 (Real Train / Test) | 생성 모델 | 한 줄 요약 |
|---|---|---|---|---|---|---|
| [EXP-001](EXP-001_credit_fraud_10k.md) | 2026-09-20 ~ 09-22 | ✅ 완료 | `credit_card_fraud_10k` (Kaggle, 10k rows) | 8,000 / 1,000 (test fraud 15건) | TabDiff (8,000 steps) | 파이프라인 구축용 소규모 실험. 전체 분포는 거의 일치, **fraud subgroup과 TSTR(PR-AUC 78%)에서 손실** |
| [EXP-002](EXP-002_fraud_detection.md) | 2026-09-21 ~ 진행 중 | 🟡 진행 중 | `fraudTrain/fraudTest` (Kaggle Sparkov, 1.85M rows) | 1,167,007 / 555,719 (test fraud 2,145건) | TabDiff (8,000 steps) | 대규모 재현. **TSTR PR-AUC 95% 유지**, 대신 fraud 비율 1.7배 과대 생성 · city/job 관계 약화. Singling-Out 실행 실패 |
| [EXP-003](EXP-003_amount_fraud_category.md) | 2026-09-25 ~ 09-25 | ✅ 완료 | EXP-002와 동일 (분석만, 학습 없음) | 1,050,306 (TabDiff 학습분) vs Synthetic 1,167,007 | — (EXP-002 합성 재사용) | Amount–Fraud–Category 조건부 구조. `P(amt \| Fraud, category)` KS Complement **0.48–0.78** (정상 0.92–0.99). Synthetic fraud의 11% 가 Real fraud 0건 셀에 생성 |
| [EXP-004](EXP-004_conditional_fidelity_screening.md) | 2026-09-25 ~ 09-25 | ✅ 완료 | EXP-002와 동일 (분석만, 학습 없음) | 〃 | — (EXP-002 합성 재사용) | 사전 고정한 X×Fraud×Z 5개 조합 screening (permutation null). 5개 모두 fraud가 더 나쁘고, **amt×category가 가장 큼** (fraud excess D 0.272 vs 다른 조합 0.026–0.118) |
| [EXP-005](EXP-005_fraud_amount_mixture.md) | 2026-09-25 ~ 09-25 | ✅ 완료 | EXP-002와 동일 (분석만, 학습 없음) | 〃 | — (EXP-002 합성 재사용) | category별 Synthetic fraud 금액을 Real 분포 3개의 혼합으로 분해. "평탄화" · "정상 쪽 이동" 어느 쪽으로도 **충분히 설명되지 않음** (14개 모두 유의한 잔차). 정상 대조군은 정상 복원 |
| [EXP-006](EXP-006_fidelity_utility_linkage.md) | 2026-09-25 ~ 09-25 | ✅ 완료 | EXP-002 분할 그대로 (TRTR/TSTR 재학습, 결과 동일 재현) | 1,167,007 / 555,719 (test fraud 2,145건) | — (EXP-002 합성 재사용) | 셀 단위 Fidelity–Utility 연관. 사전 고정 ρ(LiftLoss, ΔFNR) = 0.46 (p = 0.049, 경계선). 사후 분석: 전체 FNR 차이는 대부분 운영점 차이, 그러나 **같은 FPR에서도 LiftLoss 큰 셀에서 더 놓치는 셀별 신호** (ρ = 0.73) |
| [EXP-007](EXP-007_stronger_fidelity_metrics.md) | 2026-09-25 ~ 09-26 | ✅ 완료 | EXP-002와 동일 (분석만) | 〃 | — (EXP-002 합성 재사용) | 논문(Scassola et al.) wNMIS · XGB-C2ST. class별 C2ST(표본 수 맞춤) **Fraud 0.838 vs Normal 0.524**, 고카디널리티 제외해도 0.864. wNMIS는 amt 구조를 보지 못함 (등간격 구간) |
| [EXP-008](EXP-008_default_tabpc_baseline.md) | 2026-09-24 ~ 09-26 | ✅ 완료 (문서화) | UCI Default (실제 카드 고객, 30k rows, 연체 22.1%) | 24,300 / 3,000 (test 연체 664건) | TabPC (early stop 42 epoch) | 팀원 결과 기록. marginal · pairwise 매우 높음 (KS 0.992, SDMetrics 0.989, wNMIS 0.988), PR-AUC 유지율 97.4%, **그러나 XGB-C2ST 0.825**. Privacy Holdout 없음 |

| [EXP-013](EXP-013_default_target_privacy.md) | 2026-09-29 ~ 진행 중 | 🟡 진행 중 | UCI Default (target privacy 분석) | 24,300 / 3,000 | TabDiff · TabPC · TabSyn | target 및 subgroup Privacy 비교 |
| [EXP-014](EXP-014_fraud_detection_tabpc.md) | 2026-09-29 ~ 10-01 | ✅ 완료 (결측 명시) | EXP-002와 동일 | 1,167,007 / 555,719 | TabPC | 1,167,007행 생성, TSTR PR-AUC 0.7474, SDMetrics 0.8920, C2ST 0.7994; Singling-Out 결측 |
| [EXP-015](EXP-015_fraud_detection_tabsyn.md) | 2026-09-29 ~ 10-01 | ✅ 완료 (결측 명시) | EXP-002와 동일 | 1,167,007 / 555,719 | TabSyn | 1,167,007행 생성, TSTR PR-AUC 0.3156, SDMetrics 0.7205, C2ST 0.8368; W2 wNMIS·Singling-Out 결측 |
| [EXP-016](EXP-016_default_privacy_utility_curve.md) | 2026-09-30 ~ 진행 중 | 🟡 검토 대기 | UCI Default (checkpoint 재샘플링 · DCR 필터) | 24,300 / 3,000 | TabDiff (기존 checkpoint) | Fidelity–Utility–Privacy 곡선. Utility는 거의 불변(TSTR PR-AUC 0.538–0.556), trade-off는 privacy–fidelity 쪽. DCR 필터는 전체 MIA를 0.5로 낮추지만 연체 class에는 q = 25까지 남음 (0.548) |

상태 표기: ✅ 완료 · 🟡 진행 중 · ❌ 중단/실패 · ⏸ 보류

---

## 2. 실험 간 핵심 지표 비교

> 방향: **↑** 클수록 좋음 · **↓** 작을수록 좋음 · **→0.5** 0.5에 가까울수록 좋음

| 축 | 지표 | 방향 | EXP-001 (10k) | EXP-002 (1.17M) |
|---|---|:---:|---:|---:|
| **Fidelity** | Marginal · 수치형 KS Complement 평균 | ↑ | 0.9894 | 0.9867 |
| | Marginal · 범주형 JSD 평균 | ↓ | 0.00019 | 0.00043 |
| | Fraud 비율 Real → Synthetic | 같을수록 | 1.50% → 1.41% | 0.58% → **1.00%** (×1.72) |
| | Pairwise · Cramér's V 평균 차이 | ↓ | 0.0097 | 0.0294 |
| | Conditional · Fraud 그룹 KS Complement 평균 | ↑ | 0.8919 | 0.9416 |
| | SDMetrics Overall Quality | ↑ | 0.9914 ¹ | 0.9479 |
| | C2ST ROC-AUC | →0.5 | 0.5608 | 0.6052 |
| **Utility** | PR-AUC  TRTR → TSTR | ↑ | 0.9958 → 0.7810 | 0.8016 → 0.7635 |
| | PR-AUC 유지율 (TSTR / TRTR) | ↑ | **78.4%** | **95.2%** |
| | Recall  TRTR → TSTR | ↑ | 0.733 → 0.533 | 0.657 → 0.585 |
| **Privacy** | DCR Overfitting Protection | ↑ | 0.9062 | 0.9684 |
| | DCR Baseline Protection | ↑ | 0.2793 | 0.5849 |
| | Singling-Out risk (다변량 3열) | ↓ | 0.2251 | ❌ 실행 실패 |
| | Linkability risk | ↓ | 0.0000 | 0.0000 |
| | Inference risk (secret = `is_fraud`) | ↓ | 0.379 [0, 1] ² | 0.000 [0, 0.92] ² |

¹ EXP-001의 SDMetrics 기본 Column Pair Trends는 NaN(기준 미달)이라 Overall = Column Shapes 값만 반영됨.
² 두 실험 모두 CI가 매우 넓어 누출 증거로 해석하지 않음 (class imbalance 영향).

> Fidelity·Utility·Privacy는 하나의 점수로 합치지 않는다 (두 실험 공통 원칙).

### 2.1 조건부 구조 분석 (EXP-002 합성 데이터 재사용)

EXP-003 · EXP-004는 새 모델을 학습하지 않고 EXP-002의 Real(TabDiff 학습분)과 Synthetic을 다시 분석했다. 지표가 위 표와 달라서 따로 정리한다.

| 실험 | 지표 | 방향 | Normal | Fraud |
|---|---|:---:|---:|---:|
| EXP-003 | `P(amt \| class, category)` KS Complement 범위 (14개 category) | ↑ | 0.916 – 0.987 | **0.480 – 0.779** |
| | `P(category, amt 구간 \| class)` TVD (prevalence와 무관) | ↓ | 0.018 | **0.219** |
| | Synthetic fraud 중 Real fraud 0건 셀에 생성된 비율 | ↓ | — | 11.1% |
| EXP-004 | excess D 중앙값 · S1 amt × category | ↓ | 0.021 | **0.272** |
| | 〃 · S2 amt × transaction_hour | ↓ | 0.009 | 0.107 |
| | 〃 · S3 amt × gender | ↓ | 0.009 | 0.118 |
| | 〃 · S4 age × category | ↓ | 0.027 | 0.042 |
| | 〃 · S5 city_pop × category | ↓ | 0.022 | 0.026 |
| | (사후 참고) Z 없음 · amt | ↓ | 0.009 | 0.123 |
| EXP-005 | 3성분 혼합의 w1 (같은 class · 같은 category Real) 중앙값 | → 1 | 0.959 | 0.659 |
| | 최대 CDF 차이: 기준선 → 혼합 적합 (중앙값) | ↓ | 0.026 → 0.015 | 0.354 → **0.132** |
| | GOF 유의 category (BH < 0.05, 14개 중) | — | 14 ¹ | 14 |

**Fidelity–Utility 연결 (EXP-006, 14셀, Spearman ρ with LiftLoss)**

| 분석 | Utility 변수 | ρ | 단측 p | 비고 |
|---|---|---:|---:|---|
| **사전 고정** | ΔFNR (threshold 0.5) | 0.461 | 0.049 | 경계선 충족 |
| 사후 | ΔFNR, 두 모델 모두 FNR = 1인 5셀 제외 | 0.400 | 0.137 | |
| 사후 | ΔAUC (셀 fraud vs 전체 정상) | −0.099 | 0.627 | 고액 셀 AUC 포화 (≈ 0.9996) |
| 사후 | Δ평균 확률 | 0.701 | 0.004 | |
| 사후 | ΔFNR, TSTR을 같은 FPR로 맞춤 | **0.726** | **0.002** | 전체 FNR은 0.347 vs 0.343으로 같아짐 |

excess D = 관측 KS D − permutation null 평균 (Real/Synthetic 표본 크기 유지). 출처와 CI는 각 EXP 문서 참고.
¹ 정상은 n이 3만–12만이라 작은 차이(적합 후 최대 CDF 차이 ≤ 0.038)도 유의하게 나온다.

### 2.2 fraud_detection 생성기 3모델 비교 (EXP-002·014·015)

동일 생성량 1,167,007행과 External Real Test에서 비교했다. 자세한 설정·Fidelity·Privacy·조건부 분석·결측 사유는 [3모델 최종 비교표](../results/summary/fraud_detection/model_comparison_final.md)를 본다.

| 지표 | TabDiff | TabPC | TabSyn |
|---|---:|---:|---:|
| 생성 fraud | 11,633 | 6,752 | 3,758 |
| TSTR PR-AUC | 0.7635 | 0.7474 | 0.3156 |
| TSTR / TRTR PR-AUC | 95.2% | 93.2% | 39.4% |
| SDMetrics 기본 Overall | 0.9479 | 0.8920 | 0.7205 |
| XGBoost C2ST ROC-AUC | 0.6052 | 0.7994 | 0.8368 |
| 거리 기반 MIA ROC-AUC | 0.5094 | 0.5070 | 0.4964 |
| MIA TPR@FPR ≤1% / ≤5% | 1.03% / 5.27% | 1.00% / 5.20% | 1.27% / 4.97% |

TabSyn은 조건부 wNMIS W2가 합성 fraud 표본 부족으로 계산되지 않았고, 세 모델의 Singling-Out도 SciPy 오류로 결측이다. MIA는 같은 회원·비회원 각 3,000행과 각 모델의 전체 합성 1,167,007행을 참조했으며, ROC-AUC 신뢰구간은 모두 0.5를 포함한다. 이 값을 0 또는 성공 지표로 대체하지 않았다.

---

## 3. 공통 실험 설계

### 3.1 데이터 분할 원칙

```
원본 데이터
 ├── Real Train ───────────► TabDiff 학습 ──► Synthetic
 │                           (TabDiff 내부에서 다시 90/10 분할, 실제 학습은 90%)
 ├── Privacy Holdout ──────► Privacy 평가의 control 용도로만 사용 (학습·Utility에 사용 안 함)
 └── External Real Test ───► Utility(TRTR/TSTR) 최종 평가에만 사용
```

- **TRTR** (Train Real, Test Real): Real Train으로 학습 → Real Test로 평가. 기준선.
- **TSTR** (Train Synthetic, Test Real): Synthetic으로 학습 → 같은 Real Test로 평가.
- Fidelity의 "Real" 기준은 TabDiff가 **실제로 학습에 쓴 데이터**(내부 split 후 train)다.

### 3.2 모델

| 역할 | 모델 | 설정 (두 실험 동일) |
|---|---|---|
| 합성 데이터 생성 | **TabDiff** (공식 MinkaiXu/TabDiff 구현, 코드 수정 없음) | steps 8,000 · batch 4,096 · lr 1e-3 · diffusion timesteps 50 · 샘플링은 non-EMA `model_8000.pt` |
| Utility 분류기 (TRTR/TSTR) | **XGBoost** `XGBClassifier` | n_estimators 300 · max_depth 4 · lr 0.05 · subsample 0.9 · colsample 0.9 · `hist` · seed 42 · threshold 0.5 · 튜닝/리샘플링/class weight 없음 |
| C2ST 판별기 | **XGBoost** (위와 동일 하이퍼파라미터) | 5-fold Stratified CV, Real/Synthetic 1:1 균형 |

### 3.3 평가지표 사전

| 축 | 분석 | 지표 | 무엇을 보나 | 방향 |
|---|---|---|---|:---:|
| **Fidelity** | Marginal | KS Complement (수치형) | 컬럼별 1차원 분포 유사도 (1 − KS 통계량) | ↑ (최대 1) |
| | | JSD (범주형) | 범주 비율 분포 차이 (Jensen–Shannon divergence) | ↓ (최소 0) |
| | Pairwise | Pearson / Spearman / Cramér's V 차이 | 컬럼 쌍 간 상관·연관 구조가 보존됐나 | ↓ |
| | Conditional | `is_fraud`=1 / 0 그룹별 KS·JSD | **사기 거래 안에서의** 분포가 보존됐나 | KS ↑ / JSD ↓ |
| | Global | SDMetrics Quality (Column Shapes + Column Pair Trends) | 표준 라이브러리의 종합 품질 점수 | ↑ |
| | Global | C2ST ROC-AUC | 분류기가 Real/Synthetic을 구분할 수 있나 | →0.5 |
| **Utility** | TRTR vs TSTR | PR-AUC (주지표), ROC-AUC, F1, Precision, Recall, Balanced Acc., Accuracy | 합성 데이터로 학습한 모델이 실제 사기를 잘 잡나 | ↑ |
| | | Retention = TSTR / TRTR | 성능 유지 비율 | ↑ (100%=동일) |
| **Privacy** | DCR Overfitting Protection | SDMetrics | Synthetic이 Holdout보다 Train에 더 가까운가 (암기 여부) | ↑ |
| | DCR Baseline Protection | SDMetrics | Synthetic이 무작위 데이터보다 Real에 얼마나 가까운가 | ↑ |
| | Singling-Out | Anonymeter | 특정 레코드 하나를 특정할 수 있는 조건을 만들 수 있나 | ↓ |
| | Linkability | Anonymeter | 두 feature 묶음을 연결해 같은 레코드를 찾을 수 있나 | ↓ |
| | Inference | Anonymeter (secret = `is_fraud`) | 나머지 속성으로 target을 추론할 수 있나 | ↓ |
| **Fidelity (조건부 구조)** | Z-conditional (EXP-003) | `P(X \| class, Z)` KS Complement · Wasserstein · 분위수 차이 | 제3 조건 Z 안에서 class별 분포가 보존됐나 | KS ↑ |
| | | fraud-rate lift · `P(Z, 구간 \| class)` TVD | fraud 비율 차이와 무관한 위험 구조 보존 | lift 같을수록 / TVD ↓ |
| | Screening (EXP-004) | excess D (permutation null), p_perm, BH-FDR | 표본 크기 효과를 뺀 조건부 분포 차이 | ↓ |
| | Mixture (EXP-005) | simplex 혼합 weight · explained_fraction · GOF p | Synthetic 분포가 어떤 Real 분포들의 혼합에 가까운가, 그리고 혼합으로 설명되지 않는 잔차 | — |
| **Fidelity × Utility** | 셀 연관 (EXP-006) | Spearman ρ(LiftLoss, ΔFNR), cell-label permutation, paired bootstrap | 구조가 더 손상된 셀에서 TSTR이 더 많이 놓치는가 | ρ > 0이면 연관 |

> Privacy 지표는 모두 record-level **proxy**이며 differential privacy 같은 formal guarantee가 아니다.

---

## 4. 확보했지만 아직 쓰지 않은 데이터

| 데이터 | 경로 | 비고 |
|---|---|---|
| ULB Credit Card Fraud (`creditcard.csv`) | `data/kaggle/extracted/creditcardfraud/` | 다운로드만 됨. 아직 어떤 실험에도 사용하지 않음 |

---

## 5. 기록 규칙

1. 실험 하나 = 파일 하나 (`EXP-XXX_<이름>.md`). ID는 순서대로 증가.
2. 날짜는 `YYYY-MM-DD` (서버 시각 기준 UTC).
3. 수치는 `results/` 아래 저장된 파일에서 옮겨 적고, 출처 경로를 같이 남긴다.
4. 결과를 **관찰**과 **해석**으로 나눠 쓴다. 인과 관계는 검증 전까지 단정하지 않는다.
5. 실험이 끝나면 위의 **실험 목록**과 **비교표**를 갱신한다.
