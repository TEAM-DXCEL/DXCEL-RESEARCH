# fraud_detection · TabDiff / TabPC / TabSyn 최종 비교

Notion 요약: https://app.notion.com/p/3ea0880368c98009bb0dd923bee002ad (3. Fraud Detection).

작성: 2026-10-01 UTC. 같은 원본 분할과 17개 컬럼을 사용했다. Fidelity·Privacy의 Real 기준은 생성 모델의 실제 학습분 1,050,306행이며, Utility는 동일 External Real Test 555,719행(사기 2,145건)으로 평가했다. Singling-Out과 TabSyn 조건부 wNMIS는 성공값이 없으므로 결측으로 둔다.

## 실행 조건과 생성 결과

| 항목 | TabDiff | TabPC | TabSyn |
|---|---:|---:|---:|
| 생성 행 | 1,167,007 | 1,167,007 | 1,167,007 |
| 생성 fraud | 11,633 (0.997%) | 6,752 (0.579%) | 3,758 (0.322%) |
| 실제 gradient 학습 행 | 1,050,306 | 1,050,306 | 1,050,306 |
| 내부 검증 행 | 116,701 | 116,701 | 116,701 |
| seed | 42 | 42 | 42 |
| checkpoint 선택 | step 8,000 non-EMA | validation loss 최저, epoch 83 | VAE: validation categorical CE 최저; decoder·latent: 최종 4,000 epoch; diffusion: train loss 최저, 508 epoch에서 조기 종료 |
| 최종 실행 시간 | 약 37.4시간 | 3,062초(약 51분) | VAE 493.34분, diffusion 3,195초(약 53분), 생성 약 4분; 총 약 9시간 13분 |
| 모델별 전처리 | 공식 TabDiff 방식 | 전처리·구조 계산에 Train+Validation pool 사용; gradient는 Train만 | 공식 TabSyn process_dataset.py와 VAE 전처리 |

실제 학습 행 구성원은 세 모델에서 같다. TabPC의 전처리·구조 계산은 validation 행도 보므로 학습 행 일치만으로 모든 정보 노출 조건이 완전히 같지는 않다. TabSyn의 9월 29일 중단 실행은 최종 모델에 사용하지 않았고, 9월 30일 VAE부터 새로 학습했다. 전체 실행 seed와 공식 내부 split seed는 모델별 메타데이터에 기록했다.

## Fidelity

| 지표 | TabDiff | TabPC | TabSyn | 방향 |
|---|---:|---:|---:|:---:|
| 수치형 KS Complement 평균 | 0.98665 | 0.99740 | 0.95993 | ↑ |
| 범주형 feature JSD 평균 | 0.000428 | 0.000039 | 0.017592 | ↓ |
| Cramér's V 평균 절대 차이 | 0.02940 | 0.05606 | 0.14004 | ↓ |
| wNMIS W1, 전체 17열 | 0.94377 | 0.90523 | 0.73434 | ↑ |
| SDMetrics 기본 Overall | 0.9479 | 0.8920 | 0.7205 | ↑ |
| XGBoost C2ST ROC-AUC | 0.6052 | 0.7994 | 0.8368 | 0.5에 가까울수록 좋음 |
| C2ST, target 제외 | 0.6032 | 0.8051 | 0.8387 | 0.5에 가까울수록 좋음 |

TabSyn wNMIS W1·W1-noHC는 원본 평가가 조건부 W2에서 실패하기 전에 `wnmis_runs.csv`에 저장됐다. W1 값은 같은 전체 데이터 정의로 비교한다. W2는 고정 matched_n 6,099가 TabSyn 합성 fraud 3,758건보다 커서 비복원 추출할 수 없다. 두 차례 실행 모두 여기서 종료됐으며 W2 값은 보고하지 않는다. SDMetrics는 기본 threshold의 Overall 값을 사용한다.

### 정상·사기 그룹

| 지표 | TabDiff | TabPC | TabSyn | 방향 |
|---|---:|---:|---:|:---:|
| 정상 그룹 수치형 KS Complement 평균 | 0.98691 | 0.99741 | 0.95995 | ↑ |
| 사기 그룹 수치형 KS Complement 평균 | 0.94159 | 0.96717 | 0.91247 | ↑ |
| 사기 그룹 범주형 JSD 평균 | 0.03685 | 0.04724 | 0.08986 | ↓ |
| 사기 그룹 amt KS Complement | 0.86378 | 0.95142 | 0.74520 | ↑ |
| 생성 사기 행 수 | 11,633 | 6,752 | 3,758 | 표본 수 |

TabSyn의 합성 사기 `amt` 평균은 3,373.88로 Real 사기 530.12보다 높다. TabSyn 사기 `amt` 분포의 KS Complement 0.74520과 함께 확인해야 한다. `amt × is_fraud × category` 등 사전 정의된 조건부 분석 원본은 각 모델의 `amount_structure/`에 보존했다.

## Utility

| External Test 지표 | TRTR | TabDiff TSTR | TabPC TSTR | TabSyn TSTR | 방향 |
|---|---:|---:|---:|---:|:---:|
| PR-AUC | 0.80160 | 0.7635 | 0.74739 | 0.31560 | ↑ |
| PR-AUC 유지율 | 100% | 95.2% | 93.2% | 39.4% | ↑ |
| ROC-AUC | 0.99342 | 0.9830 | 0.99031 | 0.90842 | ↑ |
| F1 | 0.74269 | 0.7165 | 0.70539 | 0.10893 | ↑ |
| Precision | 0.85351 | 0.9242 | 0.81315 | 0.83333 | ↑ |
| Recall | 0.65734 | 0.5851 | 0.62284 | 0.05828 | ↑ |
| Balanced Accuracy | 0.82845 | 0.7924 | 0.81115 | 0.52912 | ↑ |

TabSyn TSTR의 confusion matrix는 TN 553,549, FP 25, FN 2,020, TP 125다. PR-AUC와 Recall 하락이 크다. 합성 fraud 부족 및 fraud 금액 분포 차이와 동시에 관찰됐지만 어느 요인이 얼마만큼의 성능 하락을 일으켰는지는 이 실험만으로 확정할 수 없다.

## Privacy

| 지표 | TabDiff | TabPC | TabSyn | 방향 |
|---|---:|---:|---:|:---:|
| Real Train exact match | 0 | 0 | 0 | ↓ |
| DCR Overfitting Protection | 0.9684 | 0.9791 | 0.9696 | ↑ |
| DCR Baseline Protection | 0.5849 | 0.6195 | 0.6383 | ↑ |
| Linkability risk | 0.000 | 0.000 | 0.000 | ↓ |
| Inference risk (`is_fraud`) | 0.000 | 0.000 | 0.000 | ↓ |
| Singling-Out risk | 결측 | 결측 | 결측 | ↓ |

세 모델의 exact match는 같은 실제 학습 1,050,306행을 대상으로 `scripts/evaluate_exact_match_fraud_model.py`로 검사했다. 두 모델의 Linkability risk 95% CI는 0–0.0054다. Inference risk의 95% CI는 TabPC 0–0.8242, TabSyn 0–0.9737로 넓어 점추정 0만으로 안전성을 단정하지 않는다. 세 모델 모두 Singling-Out의 Anonymeter/SciPy `x is not within the trust region` 오류로 성공값이 없다. 이는 개인정보 안전성의 증거가 아니라 측정 결측이다.

### 거리 기반 MIA (Default 2번 표와 같은 지표)

Privacy Holdout에서 노출 행을 제외한 뒤 seed 42로 비회원 3,000행을 고르고, 실제 학습 행에서 target 구성을 맞춰 회원 3,000행을 추출했다(각 군 정상 2,984·사기 16건). 세 모델 모두 **동일 query 인덱스**를 사용했다. 공격 점수는 target을 포함한 17열 mixed-type DCR에서 전체 합성 1,167,007행 중 가장 가까운 행까지의 거리의 음수다. 전체 데이터 참조에 GPU float32를 사용했고, 작은 표본에서 공식 SDMetrics 거리와 최대 오차는 6.1×10⁻⁸ 이하였다. 부트스트랩 1,000회, seed 42. TPR@FPR은 FPR 상한 이하의 ROC 점에서 최대 TPR로 정의했다.

| 지표 | TabDiff | TabPC | TabSyn | 방향 |
|---|---:|---:|---:|:---:|
| MIA ROC-AUC (95% CI) | 0.5094 [0.4944, 0.5239] | 0.5070 [0.4927, 0.5214] | 0.4964 [0.4817, 0.5117] | →0.5 |
| TPR@FPR ≤1% | 1.03% | 1.00% | 1.27% | ↓ |
| TPR@FPR ≤5% | 5.27% | 5.20% | 4.97% | ↓ |

세 신뢰구간 모두 0.5를 포함한다. Global MIA에는 군당 fraud가 16건뿐이라 사기 class의 membership 위험을 따로 판정할 수 없다. 이 점추정은 개인정보 보호의 수학적 보장이 아니다. 원본: `results/privacy/fraud_detection/{tabdiff,tabpc,tabsyn}/mia/summary.json`, 실행기 `scripts/evaluate_mia_fraud_detection.py`.

## 관찰과 해석의 경계

- 관찰: TabPC는 수치·범주 marginal 및 사기 `amt` 분포가 가장 가깝지만, 관계 지표와 C2ST에서는 TabDiff보다 차이가 크다. TSTR PR-AUC는 TabDiff보다 낮다.
- 관찰: TabSyn은 이 비교에서 Fidelity와 Utility의 여러 지표가 가장 낮고, fraud 비율은 Real보다 약 44.5% 낮다. DCR 점수만으로 이 손실을 상쇄하거나 하나의 품질 순위를 만들지 않는다.
- 가능한 원인: 희소 사기 class와 고카디널리티 범주의 재현 난도가 TabSyn 결과에 영향을 주었을 수 있다. 이 비교는 원인 분해 실험이 아니므로 인과 결론은 보류한다.
- 한계: TabSyn 조건부 wNMIS W2와 세 모델 Singling-Out이 결측이다. Global MIA의 fraud query는 군당 16건이라 minority-specific 위험을 평가하기 어렵다. 데이터는 Sparkov 시뮬레이션 거래이므로 실제 금융 고객 위험으로 일반화하지 않는다.

## 근거와 재현

- TabDiff: `experiments/EXP-002_fraud_detection.md`, `results/fidelity/fraud_detection/`, `results/utility/fraud_detection/tstr/`, `results/privacy/fraud_detection/tabdiff/exact_match/summary.json` 및 기존 Privacy 결과.
- TabPC: `results/tabpc/fraud_detection/full/attempt2/status.json`, `results/tabpc/fraud_detection/evaluation/combined_status.json`, `results/tabpc/fraud_detection/full/attempt2/comprehensive_integrity.json`.
- TabSyn: `results/tabsyn/fraud_detection/full/status.json`, `results/tabsyn/fraud_detection/evaluation/combined_status.json`, `results/tabsyn/fraud_detection/full/comprehensive_integrity.json`, `results/fidelity/fraud_detection/tabsyn/wnmis/wnmis_w1_summary.csv`.
- 실행 명령과 중단·재시도 이력: `experiments/EXP-014_fraud_detection_tabpc.md`, `experiments/EXP-015_fraud_detection_tabsyn.md`, `김영석/checklist/FRAUD_DETECTION_TABPC_TABSYN_CHECKLIST.md`.
