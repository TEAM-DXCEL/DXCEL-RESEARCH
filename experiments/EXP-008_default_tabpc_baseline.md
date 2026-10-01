# EXP-008 · default_credit — TabPC baseline (UCI Default, 공통 평가 프로토콜)

> 이 문서는 팀원이 수행한 TabPC 학습 · 평가 결과를 **기록만** 한 것이다 (2026-09-26 문서화). 새로 계산한 수치는 없다. 모든 수치는 아래 `results/` 파일에서 옮겼다.

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-24 ~ 2026-09-26 |
| **상태** | ✅ 완료 (결과 문서화) |
| **데이터셋** | UCI Default of Credit Card Clients (대만 카드 고객 실제 데이터) — 30,000 rows, 연체 22.1% |
| **생성 모델** | TabPC (Probabilistic Circuit, 공식 `train_scripts.pc_sota`, 코드 수정 없음) |
| **평가 모델** | XGBoost (TRTR / TSTR / C2ST) |
| **평가 축** | Fidelity · Utility · Privacy (`EVALUATION_PROTOCOL.md`) |
| **한 줄 결론** | marginal · pairwise 지표는 매우 높다 (KS Complement 평균 0.992, SDMetrics 0.989, wNMIS 0.988). Utility도 유지된다 (PR-AUC 유지율 97.4%). 그러나 **XGB-C2ST는 AUC 0.825로 Real/Synthetic을 잘 구분한다** |

---

## 1. 왜 했나

- `EVALUATION_PROTOCOL.md`: "모든 generator(TabDiff, TabPC, TabTreeFormer)에 동일한 평가 protocol을 적용한다." TabPC는 Scassola et al.(UAI 2026, EXP-007 참고)의 생성 모델이다.
- UCI Default를 고른 이유와 그 밖의 배경: **(팀원 확인 필요)**

---

## 2. 설정 한눈에 보기

### 2.1 데이터셋

| 원본 | Rows | 연체 (target=1) | 비고 |
|---|---:|---:|---|
| `data/raw/default_credit/default of credit card clients.xls` | 30,000 | 22.1% | SHA256 `30c6be3a…0933`. `ID` 컬럼 제외 |

| Split | Rows | 연체 | 연체 비율 | 용도 |
|---|---:|---:|---:|---|
| Train | 24,300 | 5,375 | 22.12% | TabPC gradient 학습, TRTR 학습, **Fidelity · Privacy의 Real 기준** |
| Validation | 2,700 | 597 | 22.11% | TabPC 내부 early stopping |
| ↳ TabPC 입력 pool (Train + Validation) | 27,000 | 5,972 | 22.12% | TabPC 공식 코드가 내부에서 90/10으로 다시 분할 → Train/Validation과 동일함을 hash로 검증 |
| Test | 3,000 | 664 | 22.13% | TRTR / TSTR 평가. Privacy control로도 재사용 (§6) |
| **Synthetic** | 24,300 | 5,370 | **22.10%** | TabPC 생성 결과 |

- 분할: 층화 (target), outer test 10%, 나머지의 10%를 validation, seed 42 (`split_metadata.json`)
- 이 분할에는 **Privacy Holdout이 없다** (EXP-002와 다름)

### 2.2 Feature schema

| 역할 | 컬럼 |
|---|---|
| 수치형 (14) | `LIMIT_BAL`, `AGE`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6` |
| 범주형 (9) | `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_0`, `PAY_2`–`PAY_6` |
| Target | `default payment next month` (0/1) |
| 제외 | `ID` |

### 2.3 모델

| 역할 | 모델 | 설정 |
|---|---|---|
| 합성 | TabPC | chow-liu-tree region graph, CP layer, input · sum units 512, RAdam lr 0.1, batch 512, 최대 150 epoch, patience 10, ReduceLROnPlateau, seed 42 |
| 학습 결과 | | best epoch 32 / 종료 42 (early stop), best validation loss 11.4355, 학습 34.3초 (RTX 6000 Ada, GPU 1번) |
| 샘플링 | best checkpoint | 24,300행, 0.96초 |
| Utility · C2ST | XGBoost | n_estimators 300 · max_depth 4 · lr 0.05 (EXP-002와 같은 계열), threshold 0.5, test는 평가에만 사용 |

### 2.4 평가지표

`EVALUATION_PROTOCOL.md` §2–4를 따른다. C2ST는 Real 24,300 vs Synthetic 24,300, 5-fold, target 포함 / 제외 두 가지.

---

## 3. 한 일 (타임라인)

| 날짜 | 단계 | 스크립트 | 결과 위치 | 상태 |
|---|---|---|---|:---:|
| 09-24 | 데이터 준비 · 분할 · TabPC 입력 형식 변환 | `prepare_default_credit_tabpc.py` | `data/processed/default_credit/` | ✅ |
| 09-26 | Smoke run 3회 | `run_tabpc_smoke*.py` | `results/tabpc/default_credit/smoke/` | ✅ |
| 09-26 | Full run 1차 — 실패 (`guarded_split()`에 `train_size` 인자 오류) | `run_tabpc_full_default.py` | `results/tabpc/default_credit/full/20260926T080117Z/` | ❌ |
| 09-26 | Full run 2차 — 학습 · 샘플링 · 무결성 검사 완료 | `run_tabpc_full_default.py` | `results/tabpc/default_credit/full/20260926T080319Z/`, `data/synthetic/default_credit/tabpc_main_best_24300.csv` | ✅ |
| 09-26 | Fidelity | `evaluate_tabpc_default_fidelity.py` | `results/fidelity/default_credit/tabpc_main/` | ✅ |
| 09-26 | Utility | `evaluate_tabpc_default_utility.py` | `results/utility/default_credit/tabpc_main/` | ✅ |
| 09-26 | Privacy (Exact Match · DCR · MIA) | `evaluate_tabpc_default_privacy*.py` | `results/privacy/default_credit/tabpc_main/` | ✅ |

**샘플링 무결성**: NaN 0 · 잘못된 범주 0 · Synthetic 내부 중복 4행 · Real Train과 완전히 같은 행 9개.

---

## 4. 결과

> 방향: **↑** 클수록 좋음 · **↓** 작을수록 좋음 · **→0.5** 0.5에 가까울수록 좋음

### 4.1 Fidelity (`results/fidelity/default_credit/tabpc_main/summary.json`)

| 분석 | 지표 | 값 | 방향 |
|---|---|---:|:---:|
| Marginal | 수치형 KS Complement 평균 (최저) | 0.9922 (`LIMIT_BAL` 0.9895) | ↑ |
| | 범주형 JSD 평균 (최대) | 0.00005 (`EDUCATION` 0.00012) | ↓ |
| | 연체 비율 Real → Synthetic | 22.12% → 22.10% | 같을수록 |
| Pairwise | Pearson / Spearman / Cramér's V 평균 차이 | 0.039 / 0.025 / 0.036 | ↓ |
| | 최대 차이 쌍 | Pearson · Spearman `LIMIT_BAL`–`PAY_AMT6` (0.138 / 0.150), Cramér's V `PAY_0`–`PAY_2` (0.194) | ↓ |
| | wNMIS (276쌍, Real 등간격 10구간) | 0.9878 | ↑ |
| Global | SDMetrics Overall (Shapes / Pair Trends) | 0.9892 (0.9935 / 0.9849) | ↑ |
| | **XGB-C2ST AUC, target 포함** | **0.825** (fold 0.818–0.830) | →0.5 |
| | XGB-C2ST AUC, target 제외 | 0.822 | →0.5 |

### 4.2 Utility (`results/utility/default_credit/tabpc_main/metrics.csv`, Test 3,000, 연체 664)

| 지표 | TRTR | TSTR | 유지율 |
|---|---:|---:|---:|
| **PR-AUC** | 0.5618 | 0.5474 | **97.4%** |
| ROC-AUC | 0.7862 | 0.7645 | 97.2% |
| F1 | 0.4721 | 0.4625 | 98.0% |
| Precision | 0.6971 | 0.6896 | 98.9% |
| Recall | 0.3569 | 0.3479 | 97.5% |
| Balanced Accuracy | 0.6564 | 0.6517 | 99.3% |

### 4.3 Privacy (`results/privacy/default_credit/tabpc_main/summary.json`)

| 분석 | 지표 | 값 | 방향 | 메모 |
|---|---|---:|:---:|---|
| Exact Match | Real Train과 같은 행 | 9 / 24,300 (0.037%) | ↓ | Synthetic 내부 중복 4행 |
| DCR Overfitting | Protection score | 0.9959 | ↑ | Train에 더 가까움 42.7% / control에 더 가까움 57.3% (1,000행 × 20회) |
| MIA (nearest-synthetic DCR) | ROC-AUC [95% CI] | 0.502 [0.488, 0.517] | →0.5 | member 2,994 vs non-member 2,994 (class 층화) |

---

## 5. 관찰 · 해석

**관찰**
1. marginal · pairwise · wNMIS · SDMetrics 지표가 모두 0.98 이상이다. 연체 비율도 거의 같다 (차이 0.02%p).
2. **그런데 XGB-C2ST는 AUC 0.825로 높다.** 같은 설정의 EXP-002(Sparkov + TabDiff) C2ST 0.605보다 훨씬 높다. target을 빼도 0.822다.
3. Utility는 PR-AUC 유지율 97.4%로 잘 유지된다.
4. Privacy proxy에서는 암기 징후가 보이지 않는다 (DCR 0.996, MIA AUC 0.502).

**해석** (추정)
- 관찰 1 · 2는 "높은 marginal · pairwise fidelity가 joint 분포 보존을 보장하지 않는다"는 EXP-002 ~ 007의 관찰과 같은 방향이다. 어느 구조에서 차이가 나는지는 이 결과만으로 알 수 없다 → EXP-009.
- C2ST 0.825가 어떤 feature에서 오는지(feature importance)는 기록되지 않았다.

---

## 6. 한계 · 이슈

| 구분 | 내용 |
|---|---|
| Privacy control | 이 분할에는 Privacy Holdout이 없어서 **External Test를 non-member control로 재사용**했다 (이미 Utility 평가에 쓰인 데이터). 전용 holdout이 아니다 |
| Generator 노출 | TabPC 공식 코드는 전처리와 구조(chow-liu tree)를 Train + Validation 27,000행으로 만든다. gradient 학습은 Train 24,300행만 쓴다. Validation은 privacy control로 쓰지 않았다 |
| Full run 1차 실패 | 분할 검증용 wrapper가 공식 코드의 `train_size` 인자를 받지 못해 실패. 2차에서 수정 후 완료 |
| 반복 | 생성 1회 (seed 42). 여러 seed에서의 변동은 확인하지 않았다 |

---

## 7. 다음 단계 (TODO)

- [ ] EXP-009: 이 Synthetic에서 EXP-003/004 방식의 조건부 fidelity 재현
- [ ] (팀원 확인) 데이터셋 선택 이유 · 추가 배경 기록

---

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| Seed | 분할 42 · TabPC 42 · 평가 42 |
| 입력 SHA256 | train `fa228b52…eb6f` · validation `41fd2688…c209` · test `1dcc5f95…5c95315` · synthetic `48f937ff…3756` |
| 체크포인트 | `TabPC/artifacts/default_credit_full/20260926T080319Z_pc_default/model/torch_circuit.pth` (SHA256 `4f111b91…817c`) |
| 설정 | `…/20260926T080319Z_pc_default/config.json` |
| 평가 프로토콜 | `EVALUATION_PROTOCOL.md` |
| 환경 | pandas 2.3.3 · scipy 1.15.3 · sklearn 1.7.2 · xgboost 3.2.0 · sdmetrics 0.31.1 |
