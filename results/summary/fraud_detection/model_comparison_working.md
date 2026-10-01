# 최종 비교표로 이동

최신 3모델 결과는 [model_comparison_final.md](model_comparison_final.md)에 있다. 이 파일의 기존 중간 수치는 2026-09-30 UTC 당시 기록이다.

# fraud_detection 모델 비교 — 진행 중

2026-09-30 UTC 기준. TabSyn VAE 재실행 중이므로 이 표는 중간 기록이다. Fidelity의 Real 기준은 세 모델 모두 TabDiff 실제 학습분 1,050,306행이며 Utility의 External Real Test는 동일하다.

## 모델과 입력

| 항목 | TabDiff | TabPC | TabSyn |
|---|---|---|---|
| 생성량 | 1,167,007 | 1,167,007 | 대기 |
| gradient 학습 행 | 1,050,306 | 1,050,306 | 1,050,306 (VAE 재실행 중) |
| 내부 validation | 116,701 | 116,701 | 116,701 |
| seed | 42 | 42 | 42 |
| 전처리 fit 범위 | 공식 TabDiff 전처리 설정, EXP-002 참조 | Train + Validation pool | 공식 TabSyn `process_dataset.py`; Train/Validation 분리 |
| checkpoint 선택 | step 8,000 non-EMA `model_8000.pt` | validation loss 최저, epoch 83 | VAE model: validation CE 최저, decoder·latent: 최종 epoch / diffusion: train loss 최저 (대기) |
| 학습 시간 | 약 37.4시간 | 3,062초 (약 51분) | 중단된 첫 VAE 1,433 epoch 약 2시간 55분; 새 전체 실행 진행 중 |
| 평가 설정 | EXP-002 원본 | EXP-002와 같은 Real·seed·표본 크기·지표 계산 | 동일 설정 예약 |

TabPC의 chow-liu 구조·전처리는 Train + Validation pool을 보지만 gradient 학습은 Train 행만 사용한다. 이 노출 범위는 TabDiff·TabSyn과의 해석에서 구분한다.

## 완료된 평가 수치

| 지표 | TabDiff | TabPC | TabSyn | 방향 |
|---|---:|---:|---:|:---:|
| 수치형 KS Complement 평균 | 0.98665 | 0.99740 | 대기 | ↑ |
| 범주형 feature JSD 평균 | 0.000428 | 0.000039 | 대기 | ↓ |
| Cramér's V 평균 절대 차이 | 0.02940 | 0.05606 | 대기 | ↓ |
| fraud 그룹 수치형 KS Complement 평균 | 0.9416 | 0.96717 | 대기 | ↑ |
| wNMIS (full, W1) | 0.94377 | 0.90523 | 대기 | ↑ |
| SDMetrics 기본 Overall | 0.9479 | 0.89202 | 대기 | ↑ |
| XGBoost C2ST ROC-AUC | 0.6052 | 0.79939 | 대기 | →0.5 |
| TSTR PR-AUC | 0.7635 | 0.74739 | 대기 | ↑ |
| TSTR / TRTR PR-AUC | 95.2% | 93.2% | 대기 | ↑ |
| DCR Overfitting Protection | 0.9684 | 0.9791 | 대기 | ↑ |
| DCR Baseline Protection | 0.5849 | 0.61954 | 대기 | ↑ |
| Real Train exact match | EXP-002 참조 | 0 | 대기 | ↓ |
| Singling-Out | 결측 (SciPy 오류) | 결측 (같은 오류, 2회 실패) | 대기 | ↓ |

## 관찰과 한계

TabPC는 marginal 지표와 target 비율은 TabDiff보다 Real에 가깝다. 반면 범주형 관계 차이와 C2ST 분류 가능성은 더 크고, TSTR PR-AUC도 낮다. 단일 지표를 전체 품질 결론으로 사용하지 않는다. TabPC Singling-Out은 성공값이 없으므로 Privacy 비교에서 결측으로 취급한다. TabSyn의 2026-09-29 VAE는 1434/4000 epoch 도중 종료되어 상태와 best checkpoint를 보존했다. 공식 학습 상태를 정확히 재개할 수 없어 2026-09-30 GPU 1에서 동일 설정으로 VAE부터 다시 시작했다. TabSyn이 완료되면 동일 지표를 추가하고 원인 추정은 별도로 기록한다.

원본: `experiments/EXP-002_fraud_detection.md`, `experiments/EXP-014_fraud_detection_tabpc.md`, `results/fidelity/fraud_detection/tabpc/`, `results/utility/fraud_detection/tabpc/tstr/`, `results/privacy/fraud_detection/tabpc/`.
