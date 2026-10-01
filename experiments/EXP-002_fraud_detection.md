# EXP-002 · fraud_detection — 대규모 Sparkov 데이터로 재현

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-21 ~ (진행 중) |
| **상태** | 🟡 진행 중 — Singling-Out 실행 실패, 통합 요약 미작성 |
| **데이터셋** | Kaggle Sparkov 시뮬레이션 거래 데이터 `fraudTrain.csv` + `fraudTest.csv` — 1,852,394 rows, fraud 0.52% |
| **생성 모델** | TabDiff (공식 구현, EXP-001과 같은 설정, 8,000 steps) |
| **평가 모델** | XGBoost (TRTR / TSTR / C2ST) |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | **TSTR PR-AUC 유지율 95.2%** 로 EXP-001(78.4%)보다 크게 개선. 대신 합성 데이터의 **fraud 비율이 1.72배로 과대 생성**됐고, 고카디널리티 범주(`city`, `job`)와 fraud의 관계가 약해짐 |

---

## 1. 왜 했나

EXP-001의 한계를 해소하기 위해:

| EXP-001의 한계 | EXP-002에서의 대응 |
|---|---|
| 10k rows 개발용 데이터 | 약 185만 rows |
| External Test의 fraud 15건 → 지표가 불안정 | External Test fraud **2,145건** |
| Fraud subgroup 108건으로 작음 | TabDiff 학습분 fraud 6,099건 |
| 직접 식별자·준식별자가 없어 privacy 공격이 proxy에 그침 | 지역(city/state/위경도)·직업·나이 등 준식별자 포함 |
| 한 데이터셋에 대한 결과 | 다른 데이터셋에서 같은 프로토콜 재현 |

---

## 2. 설정 한눈에 보기

### 2.1 데이터셋

| 원본 파일 | Rows | Fraud | Fraud 비율 | 기간 | 고유 카드 수 |
|---|---:|---:|---:|---|---:|
| `fraudTrain.csv` | 1,296,675 | 7,506 | 0.579% | 2019-01-01 ~ 2020-06-21 | 983 |
| `fraudTest.csv` | 555,719 | 2,145 | 0.386% | 2020-06-21 ~ 2020-12-31 | 924 |

- Sparkov 기반 **시뮬레이션** 데이터 → 실제 금융 고객의 재식별 위험으로 확대 해석하지 않는다.
- 결측치 0, 중복 행 0.
- 두 파일에 공통으로 등장하는 카드가 908개 (test 기준 98.3%).

**분할**

```
fraudTrain.csv (1,296,675) ──┬── Real Train 90% (1,167,007) ──► TabDiff 내부 split
                             │                                  ├─ 실제 학습 90% (1,050,306)  ← Fidelity/Privacy의 Real 기준
                             │                                  └─ 내부 test 10% (116,701)
                             └── Privacy Holdout 10% (129,668)
fraudTest.csv  (555,719)  ─────── External Real Test (시간상 뒤쪽 구간)
```

| Split | Rows | Normal | Fraud | Fraud 비율 | 용도 |
|---|---:|---:|---:|---:|---|
| Real Train | 1,167,007 | 1,160,252 | 6,755 | 0.579% | TRTR 학습, TabDiff 입력 |
| ↳ TabDiff 실제 학습분 | 1,050,306 | 1,044,207 | 6,099 | 0.581% | Fidelity · Privacy의 Real 기준 |
| Privacy Holdout | 129,668 | 128,917 | 751 | 0.579% | Privacy 평가 control |
| External Real Test | 555,719 | 553,574 | **2,145** | 0.386% | TRTR / TSTR 평가 |
| **Synthetic** | 1,167,007 | 1,155,374 | **11,633** | **0.997%** | TabDiff 생성 결과 |

- 분할: `fraudTrain` 안에서 `StratifiedShuffleSplit` (stratify=`is_fraud`, test_size 0.1, seed 42). `fraudTest`는 그대로 사용.
- TabDiff 내부 split은 공식 `process_dataset.py`가 seed 1234로 수행 (우리 seed 42와 별개).
- 행 단위 분할이라 **같은 카드 소유자가 Train과 Holdout 양쪽에 있을 수 있다** → 개인 단위가 아닌 레코드 단위 위협 모델.

### 2.2 Feature schema

| 역할 | 컬럼 | 비고 |
|---|---|---|
| 수치형 (7) | `amt`, `lat`, `long`, `city_pop`, `merch_lat`, `merch_long`, `age` | `age` = 거래 시점 기준 나이 (`dob`에서 계산) |
| 범주형 (9) | `transaction_hour` (24), `transaction_weekday` (7), `transaction_month` (12), `category` (14), `gender` (2), `state` (51), **`merchant` (693)**, **`city` (894)**, **`job` (494)** | 굵게 = 고카디널리티 |
| Target | `is_fraud` (0/1) | |
| **제외** | `Unnamed: 0`, `cc_num`, `first`, `last`, `street`, `trans_num`, `unix_time`, `zip` | 식별자·row ID·중복 시간정보·고카디널리티 위치 |
| 파생 후 제외 | `trans_date_trans_time` → hour/weekday/month, `dob` → age | |

> `merchant` 값의 `fraud_` 접두사는 모든 행에 붙어 있는 이름의 일부이며 target 정보가 아니다.

### 2.3 모델

| 역할 | 모델 | 설정 |
|---|---|---|
| 합성 | TabDiff (파라미터 10.66M) | steps 8,000 · batch 4,096 · lr 1e-3 · timesteps 50 · 학습 **약 37.4시간** (09-21 06:00 ~ 09-22 19:23) |
| 샘플링 | TabDiff `model_8000.pt` (non-EMA) | 1,167,007 rows, 864초, GPU peak 2.4 GiB |
| Utility | XGBoost | 공통 설정 ([README 3.2](README.md#32-모델)). 전처리: 수치 passthrough, 범주 one-hot (2,198차원). 학습 데이터에만 fit |
| C2ST | XGBoost | Real 1,050,306 vs Synthetic 1,050,306(무작위 추출), 5-fold |

### 2.4 평가지표 (무엇을 무엇과 비교했나)

| 축 | 분석 | 비교 대상 | 주요 지표 |
|---|---|---|---|
| Fidelity | Marginal / Pairwise / Conditional / SDMetrics / C2ST | TabDiff 학습분(1,050,306) vs Synthetic(1,167,007) | KS Complement, JSD, 상관 차이, Quality score, C2ST AUC |
| Utility | TRTR vs TSTR | Real Train / Synthetic → External Real Test | **PR-AUC** (주), ROC-AUC, F1, Recall 등 |
| Privacy | DCR (1,000행 subsample × 20회) | Train vs Synthetic vs Holdout | Protection score |
| Privacy | Anonymeter (500 attacks) | Train vs Synthetic vs Holdout | Singling-Out / Linkability / Inference risk |

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 09-21 | 원본 구조 분석, schema·split 제안 | `prepare_fraud_detection_protocol.py` | `results/preparation/fraud_detection/` | ✅ |
| 09-21 | Train / Holdout / Test 분할 생성 | `create_fraud_detection_splits.py` | `data/processed/fraud_detection/` | ✅ |
| 09-21 | TRTR 기준선 학습 | `train_real_baseline_fraud_detection.py` | `results/utility/fraud_detection/trtr/` | ✅ |
| 09-21 | TabDiff 전처리 + 검증 | TabDiff `process_dataset.py`, `audit_tabdiff_fraud_detection.py` | `results/tabdiff/fraud_detection/preprocessing/` | ✅ |
| 09-21 ~ 09-22 | TabDiff 학습 (8,000 steps, 37.4h) | TabDiff `main.py` | `results/tabdiff/fraud_detection/training/` | ✅ |
| 09-23 | 합성 데이터 1,167,007행 샘플링 + 유효성 검사 | `run_generate_tabdiff_fraud_detection.py` | `results/tabdiff/fraud_detection/sampling/` | ✅ |
| 09-23 | Fidelity · Marginal / Pairwise / Conditional / SDMetrics / C2ST | `evaluate_*_fidelity_fraud_detection.py`, `evaluate_sdmetrics_quality_fraud_detection.py` | `results/fidelity/fraud_detection/` | ✅ |
| 09-23 | Utility · TSTR | `train_synthetic_tstr_fraud_detection.py` | `results/utility/fraud_detection/tstr/` | ✅ |
| 09-23 | Privacy · DCR Overfitting / Baseline | `evaluate_dcr_*_fraud_detection.py` | `results/privacy/fraud_detection/dcr_*/` | ✅ |
| 09-23 | Privacy · Singling-Out | `evaluate_anonymeter_singling_out_fraud_detection.py` | `results/privacy/fraud_detection/anonymeter_singling_out*/` | ❌ |
| 09-23 | Privacy · Linkability | `evaluate_anonymeter_linkability_fraud_detection.py` | `results/privacy/fraud_detection/anonymeter_linkability/` | ✅ |
| 09-23 | Privacy · Inference (`is_fraud`) | `evaluate_anonymeter_inference_fraud_detection.py` | `results/privacy/fraud_detection/anonymeter_inference/` | ✅ |
| — | 통합 요약 (`results/summary/fraud_detection/`) | — | — | ⏳ 미작성 |

**샘플링 유효성 검사**: NaN 0 · Inf 0 · 중복 행 0 · 학습 데이터와 완전히 같은 행 0 · 수치형 값이 Real 범위를 벗어난 비율 0%.

---

## 4. 결과

### 4.1 Fidelity — 얼마나 닮았나

| 분석 | 지표 | 값 | 방향 |
|---|---|---:|:---:|
| Marginal | 수치형 KS Complement 평균 (최저) | 0.9867 (`age` 0.9784) | ↑ |
| | 범주형 JSD 평균 (최대) | 0.00043 (`city` 0.00285) | ↓ |
| | **Fraud 비율 Real → Synthetic** | **0.581% → 0.997%** (×1.72, +0.42%p) | 같을수록 |
| Pairwise | Pearson / Spearman 평균 차이 | 0.0044 / 0.0052 | ↓ |
| | Cramér's V 평균 차이 (최대 쌍) | 0.0294 (`gender`↔`city` 0.2126) | ↓ |
| Global | SDMetrics Overall Quality | 0.9479 | ↑ |
| | └ Column Shapes / Column Pair Trends | 0.9881 / 0.9077 (136쌍 중 26쌍만 평가됨) | ↑ |
| | C2ST ROC-AUC [95% CI] | **0.6052** [0.6037, 0.6067] | →0.5 |
| | └ `is_fraud` 제외 C2ST / permutation | 0.6032 / 0.4994 | |

**`is_fraud`와의 연관성 — Real vs Synthetic (차이 큰 순)**

| Feature | 지표 | Real | Synthetic | 차이 |
|---|---|---:|---:|---:|
| `city` | Cramér's V | 0.281 | 0.088 | **0.193** |
| `job` | Cramér's V | 0.172 | 0.050 | **0.121** |
| `amt` | point-biserial | 0.222 | 0.133 | 0.090 |
| `state` | Cramér's V | 0.041 | 0.023 | 0.018 |
| `transaction_hour` | Cramér's V | 0.119 | 0.103 | 0.016 |

**C2ST에서 Real/Synthetic 구분에 가장 많이 쓰인 feature**

| 순위 | Feature | 중요도 |
|---:|---|---:|
| 1 | `city` | 53.1% |
| 2 | `job` | 35.8% |
| 3 | `state` | 7.1% |
| 4 | `category` | 1.1% |
| — | 나머지 13개 합 | 3.0% |

**Conditional — 정상 vs 사기 그룹 비교**

| 그룹 | 수치형 KS Complement 평균 | 가장 나쁜 수치형 | 범주형 JSD 평균 | 가장 나쁜 범주형 |
|---|---:|---|---:|---|
| Normal | 0.9869 | `age` 0.9790 | 0.0005 | `city` 0.0034 |
| Fraud | **0.9416** | `amt` 0.8638 | **0.0369** | `city` 0.1263 |

### 4.2 Utility — 쓸모 있나 (External Real Test, fraud 2,145건)

| 지표 | TRTR | TSTR | 차이 | 유지율 |
|---|---:|---:|---:|---:|
| **PR-AUC** | 0.8016 | 0.7635 | −0.0381 | **95.2%** |
| ROC-AUC | 0.9934 | 0.9830 | −0.0104 | 99.0% |
| F1 | 0.7427 | 0.7165 | −0.0262 | 96.5% |
| Precision | 0.8535 | **0.9242** | +0.0706 | 108.3% |
| Recall | 0.6573 | 0.5851 | −0.0723 | 89.0% |
| Balanced Accuracy | 0.8285 | 0.7924 | −0.0360 | 95.7% |
| Accuracy | 0.99824 | 0.99821 | −0.00003 | 100.0% |

| Confusion (threshold 0.5) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| TRTR | 553,332 | 242 | 735 | 1,410 |
| TSTR | 553,471 | 103 (−139) | 890 (+155) | 1,255 |

> TSTR은 오탐(FP)이 줄고 미탐(FN)이 늘었다 → 더 보수적으로 fraud를 판정. Test에 학습 때 없던 범주가 `city` 12개, `job` 3개 있음 (두 모델 공통).

### 4.3 Privacy — 원본이 새어 나가나

| 분석 | 지표 | 값 | 방향 | 메모 |
|---|---|---:|:---:|---|
| Real Train exact match | 일치 행 수 | **0** | ↓ | 2026-10-01 동일 검사기 적용; `results/privacy/fraud_detection/tabdiff/exact_match/summary.json` |
| 거리 기반 MIA | ROC-AUC · TPR@FPR ≤1% / ≤5% | 0.5094 [0.4944, 0.5239] · 1.03% / 5.27% | →0.5 / ↓ | 전용 Privacy Holdout 3,000행 비회원, class-matched 회원 3,000행; `results/privacy/fraud_detection/tabdiff/mia/summary.json` |
| DCR Overfitting | Protection score | **0.9684** | ↑ | Train에 더 가까움 49.7% / Holdout 50.3% → 암기 징후 없음 |
| DCR Baseline | Protection score | 0.5849 | ↑ | Synthetic median DCR 0.298 vs Random 0.509 |
| Singling-Out | risk | ❌ **측정 실패** | ↓ | 아래 이슈 참고 |
| Linkability | risk | 0.000 [0, 0.005] | ↓ | main / control / baseline 모두 0/500 |
| Inference (`is_fraud`) | risk | 0.000 [0, 0.918] | ↓ | main = control = 494/500 (0.984). 다수 class 정답률 99.4% |

Linkability 공격의 feature 묶음:
- A: `amt`, `transaction_hour`, `transaction_weekday`, `transaction_month`, `merchant`, `category`
- B: `age`, `gender`, `city`, `state`, `job`, `lat`, `long`, `city_pop`

---

## 5. 관찰 · 해석

**관찰**
1. **Utility가 EXP-001보다 크게 개선.** PR-AUC 유지율 78.4% → 95.2%. Test fraud가 15건 → 2,145건으로 늘어 지표 자체도 훨씬 안정적이다.
2. **Fraud 비율이 부풀려짐.** Real 0.581% → Synthetic 0.997% (1.72배). EXP-001에서는 거의 그대로(1.50% → 1.41%)였다.
3. **약점은 고카디널리티 범주.** `city`, `job`이
   - C2ST에서 Real/Synthetic을 가르는 주된 근거(합 88.9%)이고,
   - `is_fraud`와의 연관(Cramér's V)이 크게 약해졌으며 (`city` 0.281 → 0.088),
   - fraud 그룹 조건부 JSD가 가장 크다 (`city` 0.126).
4. EXP-001과 마찬가지로 fraud 그룹의 `amt` 분포가 가장 덜 재현된다 (KS Complement 0.864).
5. Privacy: DCR Overfitting 0.968로 암기 징후는 보이지 않고, DCR Baseline도 EXP-001(0.279)보다 높다(0.585).

**해석 (단정하지 않음)**
- 고카디널리티 범주의 fraud 연관이 약해진 것과 TSTR의 Recall 하락(−0.072)이 함께 관찰되지만 인과는 확인하지 않았다.
- Synthetic에 fraud가 더 많은데도 TSTR 모델이 오히려 보수적(FP↓, FN↑)인 점은 fraud 샘플의 분포 자체가 Real과 다를 가능성과 함께 추가 확인이 필요하다.
- Inference는 main과 control이 완전히 같아(494/500) 학습 데이터 특유의 누출 증거가 없다. 다만 극단적 불균형으로 CI 상한이 0.918이라 결론을 내기에 약하다.

---

## 6. 한계 · 이슈

| 구분 | 내용 |
|---|---|
| ❌ Singling-Out 실패 | Anonymeter 내부 `scipy.optimize.curve_fit`이 `ValueError: x is not within the trust region`로 중단. 기본 env(`anonymeter`)와 user-site 패키지를 끈 호환 env(`anonymeter_compat`) 둘 다 같은 오류. 10 attacks smoke test만 성공했으며 표본이 너무 작아 결과로 쓰지 않음 |
| EMA 체크포인트 | `ema_model_8000.pt`가 공식 Trainer 로더와 호환되지 않아 non-EMA `model_8000.pt`로 샘플링 (EXP-001과 동일) |
| SDMetrics | 기본 threshold로 136쌍 중 26쌍만 Pair Trends에 반영됨. threshold=0 진단 Overall은 0.9573 (보조) |
| 데이터 성격 | Sparkov 시뮬레이션 데이터. 실제 금융기관 고객 데이터의 privacy 보장으로 해석하지 않음 |
| 위협 모델 | 행 단위 split이라 같은 카드가 Train/Holdout에 공존 → 개인(cardholder) 단위 privacy 평가가 아님 |
| Privacy 규모 | DCR은 1,000행 subsample × 20회, Anonymeter는 500 attacks — 전체 100만 행 대비 작은 표본 |
| Unseen category | External Test에 학습 데이터에 없는 `city` 12개, `job` 3개 |

---

## 7. 다음 단계 (TODO)

- [ ] Singling-Out 재시도 (Anonymeter/scipy 버전 조정, 또는 입력 subsample)
- [ ] `results/summary/fraud_detection/` 통합 요약 작성 (EXP-001의 `build_master_summary_10k.py`와 같은 형식)
- [ ] Synthetic fraud 비율 1.72배 과대 생성 원인 확인
- [ ] 고카디널리티 범주(`city`, `job`, `merchant`) 처리 방식 검토
- [ ] 필요 시 `cc_num` 기준 group split으로 cardholder 단위 privacy robustness 분석

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 분할 42 · XGBoost 42 · C2ST CV/샘플링 42 · Anonymeter 42 · TabDiff 내부 split 1234 (공식 코드 고정값) |
| 원본 SHA256 | `fraudTrain.csv` fd713920…a3e75d · `fraudTest.csv` 12d553ab…c545f0 |
| 합성 데이터 | `data/synthetic/fraud_detection/tabdiff_final_1167007.csv` (159 MiB) |
| 체크포인트 | `TabDiff/tabdiff/ckpt/fraud_detection/fraud_detection_baseline/model_8000.pt` |
| 준비 노트 | `results/preparation/fraud_detection/preparation_notes.md` |
| 환경 | Python 3.10.19 · pandas 2.3.3 · numpy 1.26.4 · scikit-learn 1.7.2 · xgboost 3.2.0 · anonymeter 1.1.0 |
