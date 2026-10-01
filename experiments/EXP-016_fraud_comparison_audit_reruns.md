# EXP-016 · Fraud Detection 비교 감사 후 재실행

## 목적과 보존 원칙

EXP-002/014/015의 원래 checkpoint, 합성 CSV, 평가 결과는 보존한다. 이 실험은 TabDiff best EMA, TabPC train-only validation, TabSyn diffusion checkpoint 선택의 영향을 각각 분리한다. 세 새 출력의 스키마·생성량은 원 비교와 같이 17열·1,167,007행이다. 학습 및 샘플링 난수 seed는 42다.

## 실행 작업

| 변형 | 물리 GPU | 실행기 | 생성 CSV | 상태·로그 |
|---|---:|---|---|---|
| TabDiff best EMA | 2 | `scripts/run_tabdiff_best_ema_fraud.py` | `data/synthetic/fraud_detection/tabdiff_best_ema_1167007.csv` | `results/tabdiff/fraud_detection/best_ema_sampling/launch.json`, `logs/tabdiff_fraud_best_ema_background.log` |
| TabPC train-only | 0 | `scripts/run_tabpc_fraud_train_only.py` | `data/synthetic/fraud_detection/tabpc_train_only_best_1167007.csv` | `results/tabpc/fraud_detection/full/train_only_v1/status.json`, `logs/tabpc_fraud_train_only_background.log` |
| TabSyn diffusion 진단 | 1 | `scripts/run_tabsyn_diffusion_diagnostic.py` | `data/synthetic/fraud_detection/tabsyn_diffusion_selected_1167007.csv` | `results/tabsyn/fraud_detection/diffusion_diagnostic_v1/status.json`, `logs/tabsyn_fraud_diffusion_diagnostic_background.log` |

TabDiff는 공식 테스트 기본 checkpoint인 `best_ema_model_2.3245_4456.pt`를 재샘플링한다. 기존 VAE checkpoint를 재사용하는 TabSyn은 공식 diffusion 모델·손실·optimizer·scheduler를 사용해 600 epoch를 다시 돌리고, epoch 8/25/50/100/200/350/508/600 checkpoint를 별도로 보존한다. 기존 checkpoint도 후보에 넣는다. 각 후보의 동일 난수 200,000행을 내부 validation과 대조하여 `fraud 비율 상대오차 + fraud amt KS`가 가장 낮은 checkpoint에서 전체 CSV를 생성한다. External Test를 checkpoint 선택에 사용하지 않는다. 이 변형은 공식 원실행과 구별해 보고한다.

TabPC는 전처리와 Chow–Liu 구조를 1,050,306개 실제 학습 행에만 fit하고, 116,701개 validation은 checkpoint 선택에만 사용한다. 해당 경로의 공식 `QuantileNormalizer(invertible=True)`를 따른다.

## 후속 평가

`scripts/watch_fraud_audit_reruns.py`가 각 생성 완료 후 기존 `scripts/run_fraud_generator_evaluation.py`의 Fidelity·Utility·Privacy 14단계와 같은 MIA를 별도 출력 디렉터리에서 순차 실행한다. MIA는 실행 시점에 비어 있는 GPU를 선택한다. 감독 상태: `results/summary/fraud_detection/audit_rerun_supervisor_status.json`; 로그: `logs/fraud_audit_rerun_supervisor.log`.

TRTR의 실제 학습량을 맞춘 기준선도 `scripts/train_real_baseline_fraud_detection.py --train-path TabDiff/data/fraud_detection/train.csv`로 별도 실행한다. 출력: `results/utility/fraud_detection/trtr_actual_train/`.

## 해석 기준

새 결과는 기존 공식 기본 방식 결과를 대체하지 않는다. TabDiff best EMA, TabPC train-only, TabSyn validation-selected diffusion 각각의 변화량을 먼저 확인하고, 공통 지표가 완료된 후에만 새 모델 간 순위를 판정한다. TabSyn의 W2나 Singling-Out이 같은 이유로 실패하면 결측으로 기록한다.
