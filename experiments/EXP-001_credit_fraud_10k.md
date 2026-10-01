# EXP-001 · credit_fraud_10k — TabDiff 합성 + 3축 평가 파이프라인 구축

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-20 ~ 2026-09-22 |
| **상태** | ✅ 완료 (통합 요약까지 작성됨) |
| **데이터셋** | Kaggle `credit_card_fraud_10k.csv` — 10,000 rows, fraud 1.5% |
| **생성 모델** | TabDiff (공식 구현, 기본 설정, 8,000 steps) |
| **평가 모델** | XGBoost (TRTR / TSTR / C2ST) |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | 전체 분포는 거의 그대로 재현됐지만, **사기(fraud) 거래 subgroup의 분포**와 **TSTR 성능(PR-AUC 유지율 78.4%)**에서 손실이 관찰됨 |

---

## 1. 왜 했나

- 전체 데이터(수십만~백만 행)로 바로 가기 전에, **작은 개발용 데이터(10k)** 에서 전체 흐름을 먼저 끝까지 돌려 보기 위해.
  - 데이터 분할 → TabDiff 학습/샘플링 → Fidelity / Utility / Privacy 평가 → 통합 요약
- 평가 스크립트와 해석 원칙(점수 합산 금지, NaN을 0으로 바꾸지 않기 등)을 이 단계에서 정해 두고 다음 실험에서 재사용하려는 목적.

---

## 2. 설정 한눈에 보기

### 2.1 데이터셋

| 항목 | 값 |
|---|---|
| 원본 | `data/kaggle/extracted/credit-card-fraud-detection-dataset/credit_card_fraud_10k.csv` |
| 전체 규모 | 10,000 rows × 10 cols (fraud 151건, 1.51%) |
| 결측치 | 없음 |
| 제외 컬럼 | `transaction_id` (row ID) |
| 분할 방식 | `is_fraud` 기준 층화 분할 80 / 10 / 10, seed 42 |

| Split | Rows | Normal | Fraud | Fraud 비율 | 용도 |
|---|---:|---:|---:|---:|---|
| Real Train | 8,000 | 7,879 | 121 | 1.51% | TabDiff 학습, TRTR 학습 |
| ↳ TabDiff 실제 학습분 | 7,200 | 7,092 | 108 | 1.50% | TabDiff 내부 90% split. Fidelity의 Real 기준 |
| Privacy Holdout | 1,000 | 985 | 15 | 1.50% | Privacy 평가 control |
| External Real Test | 1,000 | 985 | **15** | 1.50% | TRTR / TSTR 평가 |
| **Synthetic** | 8,000 | 7,887 | 113 | 1.41% | TabDiff 생성 결과 |

### 2.2 Feature schema

| 역할 | 컬럼 | 비고 |
|---|---|---|
| 수치형 (4) | `amount`, `device_trust_score`, `velocity_last_24h`, `cardholder_age` | |
| 범주형 (4) | `transaction_hour` (24), `merchant_category` (5: Clothing/Electronics/Food/Grocery/Travel), `foreign_transaction` (2), `location_mismatch` (2) | 괄호 = 범주 수 |
| Target | `is_fraud` (0/1) | |

> 이름·주소·카드번호 같은 직접 식별자가 **없는** 데이터다 → Privacy 공격 결과는 실제 개인 재식별이 아니라 feature 공간에서의 proxy.

### 2.3 모델

| 역할 | 모델 | 설정 |
|---|---|---|
| 합성 | TabDiff | steps 8,000 · batch 4,096 · lr 1e-3 · timesteps 50 · 학습 약 3.4시간 (09-20 08:02~11:25) |
| 샘플링 | TabDiff `model_8000.pt` (non-EMA) | 8,000 rows 생성, 22초 |
| Utility | XGBoost | 공통 설정 ([README 3.2](README.md#32-모델)). 전처리: 수치 median impute, 범주 one-hot |

### 2.4 평가지표 (무엇을 무엇과 비교했나)

| 축 | 분석 | 비교 대상 | 주요 지표 |
|---|---|---|---|
| Fidelity | Marginal / Pairwise / Conditional / SDMetrics / C2ST | TabDiff 학습분(7,200) vs Synthetic(8,000) | KS Complement, JSD, 상관 차이, Quality score, C2ST AUC |
| Fidelity (추가) | Amount–Fraud 구조 | 위와 동일 | 금액 구간별 fraud 비율, 결합분포 JSD/TVD |
| Utility | TRTR vs TSTR | Real Train / Synthetic → External Real Test | **PR-AUC** (주), ROC-AUC, F1, Recall 등 |
| Privacy | DCR, Anonymeter | Train vs Synthetic vs Holdout | Protection score, attack risk |

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 |
|---|---|---|---|
| 09-20 | 데이터 분할 (80/10/10) | `split_credit_card_fraud_10k.py` | `data/processed/credit_card_fraud_10k/` |
| 09-20 | TRTR 기준선 학습 | `train_real_baseline_10k.py` | (값은 TSTR 결과 안에 참조로 저장) |
| 09-20 | TabDiff 학습 (8,000 steps) | TabDiff `main.py` | `TabDiff/tabdiff/ckpt/credit_fraud_10k/` |
| 09-20 | 합성 데이터 8,000행 샘플링 | `sample_tabdiff_final_8000.py` | `data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv` |
| 09-20 | Fidelity · Marginal | `evaluate_marginal_fidelity_10k.py` | `results/fidelity/credit_fraud_10k/marginal/` |
| 09-21 | Fidelity · Pairwise / Conditional / SDMetrics / C2ST | `evaluate_{pairwise,conditional}_fidelity_10k.py`, `evaluate_sdmetrics_quality_10k.py`, `evaluate_c2st_10k.py` | `results/fidelity/credit_fraud_10k/` |
| 09-21 | Utility · TSTR | `evaluate_tstr_10k.py` | `results/utility/credit_fraud_10k/tstr/` |
| 09-21 | Privacy · DCR 2종 + Anonymeter 3종 | `evaluate_dcr_*_10k.py`, `evaluate_anonymeter_*_10k.py` | `results/privacy/credit_fraud_10k/` |
| 09-21 | 통합 요약 | `build_master_summary_10k.py` | `results/summary/credit_fraud_10k/` |
| 09-22 | 추가 분석 · Amount–Fraud 구조 | `evaluate_amount_fraud_structure_10k.py` | `results/fidelity/credit_fraud_10k/amount_fraud_structure/` |

---

## 4. 결과

### 4.1 Fidelity — 얼마나 닮았나

| 분석 | 지표 | 값 | 방향 |
|---|---|---:|:---:|
| Marginal | 수치형 KS Complement 평균 (최저) | 0.9894 (`cardholder_age` 0.9861) | ↑ |
| | 범주형 JSD 평균 (최대) | 0.00019 (`transaction_hour` 0.00092) | ↓ |
| | Fraud 비율 Real → Synthetic | 1.50% → 1.41% | 같을수록 |
| Pairwise | Pearson / Spearman / Cramér's V 평균 차이 | 0.0113 / 0.0093 / 0.0097 | ↓ |
| | `is_fraud`와의 연관 차이 최대 | `location_mismatch` 0.0318 | ↓ |
| Global | SDMetrics Overall Quality | 0.9914 (Pair Trends = NaN) | ↑ |
| | C2ST ROC-AUC [95% CI] | 0.5608 [0.5448, 0.5769] (permutation 0.498) | →0.5 |

**Conditional — 정상 vs 사기 그룹 비교 (핵심)**

| 그룹 | Real / Synthetic 행수 | 수치형 KS Complement 평균 | 가장 나쁜 수치형 | 범주형 JSD 최대 |
|---|---|---:|---|---|
| Normal (`is_fraud`=0) | 7,092 / 7,887 | **0.9898** | — | `transaction_hour` 0.0009 |
| Fraud (`is_fraud`=1) | 108 / 113 | **0.8919** | `amount` 0.8525 | `transaction_hour` 0.0600 |

**Amount–Fraud 구조 (추가 분석, 09-22)**

| 지표 | Normal | Fraud |
|---|---:|---:|
| `amount` KS 통계량 | 0.0076 | **0.1475** |
| `amount` Wasserstein | 2.40 | 40.62 |

- (금액 구간 × is_fraud) 결합분포: JSD 0.00073, TVD 0.0138
- Real vs Synthetic 금액 집중도 차이가 가장 큰 곳: fraud 상위 25% 거래 (8.53%p)

### 4.2 Utility — 쓸모 있나 (External Real Test, fraud 15건)

| 지표 | TRTR | TSTR | 차이 | 유지율 |
|---|---:|---:|---:|---:|
| **PR-AUC** | 0.9958 | 0.7810 | −0.2148 | **78.4%** |
| ROC-AUC | 0.9999 | 0.9871 | −0.0129 | 98.7% |
| F1 | 0.8462 | 0.6667 | −0.1795 | 78.8% |
| Precision | 1.0000 | 0.8889 | −0.1111 | |
| Recall | 0.7333 | 0.5333 | −0.2000 | |
| Balanced Accuracy | 0.8667 | 0.7662 | −0.1005 | |
| Accuracy | 0.9960 | 0.9920 | −0.0040 | |

| Confusion (threshold 0.5) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| TRTR | 985 | 0 | 4 | 11 |
| TSTR | 984 | 1 | **7** | 8 |

### 4.3 Privacy — 원본이 새어 나가나

| 분석 | 지표 | 값 | 방향 | 메모 |
|---|---|---:|:---:|---|
| DCR Overfitting | Protection score | 0.9062 | ↑ | Train에 더 가까움 54.7% / Holdout 45.3% |
| DCR Baseline | Protection score | **0.2793** | ↑ | Synthetic median DCR 0.063 vs Random 0.226 → Real에 꽤 가까움 |
| Singling-Out | 단변량 risk | 0.000 [0, 0.005] | ↓ | |
| | 다변량(3열) risk | **0.2251** [0.186, 0.264] | ↓ | main 0.240 ≫ control 0.019 |
| Linkability | risk | 0.000 [0, 0.005] | ↓ | main / control 모두 0/500 |
| Inference (`is_fraud`) | risk | 0.379 [0, 1] | ↓ | main 0.990 ≈ control 0.984, CI가 너무 넓음 |

---

## 5. 관찰 · 해석

**관찰**
1. 전체(population) 수준에서는 marginal·pairwise 모두 차이가 매우 작다.
2. 차이는 **fraud subgroup**에 몰려 있다. fraud 그룹의 KS Complement(0.892)가 normal(0.990)보다 확연히 낮고, 특히 `amount`와 `transaction_hour`에서 크다.
3. TSTR은 TRTR보다 낮다. PR-AUC 78.4% 유지, Recall 0.20 하락, FN 4 → 7.
4. Privacy는 지표마다 다른 그림: DCR Overfitting은 양호(0.906)하지만 DCR Baseline(0.279)과 다변량 Singling-Out(0.225)은 레코드 수준 근접성을 시사.

**해석 (단정하지 않음)**
- fraud 그룹의 분포 차이와 TSTR 성능 하락이 **함께 관찰**되지만, 전자가 후자의 원인인지는 이 실험으로 확인할 수 없다.
- Inference 결과는 fraud 1.5%의 극단적 불균형 때문에 main/control 모두 정답률이 높아, 학습 데이터 특유의 누출로 보기 어렵다.

---

## 6. 한계 · 이슈

- 전체 10k rows의 개발용 데이터, TabDiff 체크포인트 1개에 대한 결과다.
- External Real Test의 fraud가 **15건**뿐이라 F1 / Precision / Recall이 1~2건에도 크게 흔들린다.
- Conditional의 fraud 그룹이 Real 108 / Synthetic 113건으로 작다.
- SDMetrics 기본 Column Pair Trends가 NaN(모든 pair가 기본 threshold 미달) → Overall Quality 0.9914는 사실상 Column Shapes만 반영. threshold=0 진단값(0.9738)은 보조로만 사용.
- 직접 식별자가 없어 Singling-Out / Linkability는 실제 재식별이 아닌 proxy.
- TabDiff EMA 체크포인트는 공식 Trainer 로더와 호환되지 않아 non-EMA `model_8000.pt`로 샘플링했다.

---

## 7. 다음 단계 → [EXP-002](EXP-002_fraud_detection.md)

- 한계로 나온 **"더 큰 데이터, 더 많은 fraud 샘플, 다른 데이터셋에서의 재현"** 을 위해 대규모 Sparkov 데이터(`fraudTrain/fraudTest`, 1.85M rows)로 같은 프로토콜을 반복.

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 분할 42 · XGBoost 42 · C2ST CV 42 |
| 합성 데이터 | `data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv` |
| 체크포인트 | `TabDiff/tabdiff/ckpt/credit_fraud_10k/credit_fraud_10k_baseline/model_8000.pt` |
| 샘플링 로그 | `logs/tabdiff_final_sampling_8000.log` |
| 통합 요약 | `results/summary/credit_fraud_10k/` (`master_summary.csv`, `key_findings.md`, `limitations.md`) |
