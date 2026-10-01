# EXP-015 · fraud_detection — TabSyn과 기존 TabDiff 비교

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-29 ~ 2026-10-01 |
| **상태** | ✅ 생성·공통 평가 완료 (W2 wNMIS·Singling-Out 결측) |
| **데이터셋** | EXP-002 Sparkov `fraud_detection`, 원래 Real Train 1,167,007행 |
| **생성 모델** | TabSyn 공식 VAE → latent diffusion → sampling |
| **평가 모델** | XGBoost (TRTR / TSTR / C2ST) |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | 1,167,007행 생성, TSTR PR-AUC 0.3156(Real 기준 0.8016). fraud 3,758건으로 과소 생성됐고 SDMetrics 0.7205, C2ST 0.8368. |

## 1. 왜 했나

EXP-002의 TabDiff 결과와 같은 Sparkov 분할·스키마·평가 조건에서 TabSyn을 비교한다. `김영석/checklist/FRAUD_DETECTION_TABPC_TABSYN_CHECKLIST.md`에 세부 완료 기준이 있다.

## 2. 설정 한눈에 보기

| Split | 행 수 | Fraud | 용도 |
|---|---:|---:|---|
| Real Train | 1,167,007 | 6,755 | 생성 모델 입력 pool, TRTR 학습 |
| ↳ 실제 학습분 | 1,050,306 | 6,099 | TabDiff와 같은 행 구성원; Fidelity·Privacy 기준 |
| ↳ 내부 validation | 116,701 | 656 | VAE validation |
| Privacy Holdout | 129,668 | 751 | Privacy control |
| External Real Test | 555,719 | 2,145 | Utility 최종 평가 |
| Synthetic 최종 | 1,167,007 | 3,758 | 생성 결과 |

- 스키마: 수치형 7개, 범주형 9개, target `is_fraud`; EXP-002와 동일.
- 공식 `process_dataset.py`에 TabDiff와 같은 원본 입력 CSV를 등록했다. 생성된 `train.csv`와 `test.csv`의 SHA-256이 TabDiff 실제 학습·검증 CSV와 각각 바이트 단위로 일치한다. 내부 split seed 1234.
- `default_credit`과 같은 공식 VAE(최대 4,000 epoch, batch 4,096)·diffusion(최대 10,001 epoch, batch 4,096) 설정과 seed 42 사용. VAE best validation CE `model.pt`, 최종 decoder/latent, diffusion 최저 train loss `model.pt`의 역할을 구분해 기록한다. 공식 source는 수정하지 않았다.
- 샘플링은 공식 diffusion·decoder 호출을 유지하고, fraud 전용 adapter `scripts/sample_tabsyn_fraud.py`가 2,048행씩 생성해 목표 1,167,007행을 기록한다. 공식 샘플러는 VAE 학습 행 수를 한 번에 생성하므로 이 데이터 규모·목표 행 수에 그대로 쓸 수 없다.
- 비교 평가: EXP-002의 External Test, Privacy Holdout, XGBoost·C2ST·DCR·Anonymeter 설정 재사용. TabDiff Singling-Out 실패는 결측으로 취급.

## 3. 한 일

| 날짜 | 단계 | 결과 위치 | 상태 |
|---|---|---|:---:|
| 2026-09-29 | 공식 전처리 첫 시도: 출력 폴더 부재로 저장 전 실패, 폴더 생성 뒤 완료 | `TabSyn/data/fraud_detection_tabsyn/` | ✅ (재시도) |
| 2026-09-29 | TabDiff와 학습·검증 CSV SHA-256 일치 확인 | `results/tabsyn/fraud_detection/full/status.json` | ✅ |
| 2026-09-29 | GPU 1 VAE 초기 실행 약 30 epoch 후 로그 보존을 위해 중단; 상태·checkpoint 보존 | `results/tabsyn/fraud_detection/attempt1/`, `TabSyn/tabsyn/vae/ckpt/fraud_detection_tabsyn_attempt1/` | ⏸ |
| 2026-09-29 | 동일 설정으로 VAE부터 재실행. 1434/4000 epoch 도중 중단 | `results/tabsyn/fraud_detection/interrupted_20260929/status.json`, `logs/tabsyn_fraud_detection_full.log` | ⏸ |
| 2026-09-30 | 이전 VAE의 중단 상태·checkpoint 보존 후 GPU 1에서 VAE부터 새 전체 실행. VAE 4,000 epoch, diffusion 조기 종료 508 epoch, 1,167,007행 생성·종합 감사 완료 | `results/tabsyn/fraud_detection/full/status.json`, `results/tabsyn/fraud_detection/full/comprehensive_integrity.json`, `logs/tabsyn_fraud_detection_full_restart.log` | ✅ |
| 2026-09-30 ~ 10-01 | 공통 평가 12단계 완료, W1 wNMIS만 부분 완료, Singling-Out 오류 결측. 세 모델 최종 비교표 작성 | `results/tabsyn/fraud_detection/evaluation/combined_status.json`, `results/summary/fraud_detection/model_comparison_final.md` | ✅ (결측 명시) |

## 4. 결과

VAE 4,000 epoch(493.34분)와 diffusion 조기 종료 508 epoch(3,195초)를 완료하고, 공식 checkpoint에서 1,167,007행 × 17열을 생성했다. 생성 fraud는 3,758건(0.322%)으로 Real 학습분 0.581%보다 44.5% 낮다. `results/tabsyn/fraud_detection/full/comprehensive_integrity.json`에서 NaN/Inf, 범주·target 오류, 내부 중복, 실제 학습 행 exact match, 수치 범위 이탈이 모두 0건이다. VAE model·encoder·decoder·latent와 diffusion model checkpoint가 모두 존재한다.

Fidelity: 수치 KS Complement 평균 0.959934, 범주형 JSD 평균 0.017592, Cramér's V 평균 절대 차이 0.140038, 사기 그룹 KS Complement 평균 0.912465, 전체 W1 wNMIS 0.734336, SDMetrics 기본 Overall 0.720540, XGBoost C2ST ROC-AUC 0.836812(target 제외 0.838695). 사기 `amt` KS Complement 0.745203, 합성 사기 평균 금액 3,373.88(Real 530.12).

Utility: 동일 External Real Test에서 TSTR PR-AUC 0.315602, TRTR 0.801597, 유지율 39.37%; ROC-AUC 0.908417, F1 0.108932, Precision 0.833333, Recall 0.058275, Balanced Accuracy 0.529115. Confusion matrix는 TN 553,549 / FP 25 / FN 2,020 / TP 125.

Privacy: 실제 학습 행 exact match 0, DCR Overfitting Protection 0.9696, DCR Baseline Protection 0.63833, Linkability risk 점추정 0(95% CI 0–0.0054), Inference risk 점추정 0(95% CI 0–0.9737). Singling-Out은 SciPy 오류로 두 번 실패해 결측이다. 별도 확장 MIA ROC-AUC 0.4964 [0.4817, 0.5117], TPR@FPR ≤1% 1.27%, ≤5% 4.97% (`results/privacy/fraud_detection/tabsyn/mia/summary.json`). 14개 평가 단계 중 12개 완료, wNMIS는 전체 W1만 완료·조건부 W2 결측, Singling-Out은 전체 결측이다(`results/tabsyn/fraud_detection/evaluation/combined_status.json`).

3모델 공통 결과와 근거는 `results/summary/fraud_detection/model_comparison_final.md`에 정리했다.

## 5. 관찰 · 해석

관찰: TabSyn의 합성 fraud 비율은 Real보다 낮고, 사기 금액 분포 차이와 TSTR 성능 하락이 동시에 나타났다. 특히 TSTR Recall은 0.0583으로 TRTR 0.6573보다 낮다. TabDiff·TabPC와 비교해 marginal·관계·C2ST·Utility 여러 지표에서도 차이가 크다. 희소 사기 class 및 고카디널리티 범주의 재현 난도가 원인일 가능성은 있지만, 원인 분해 실험이 아니므로 단정하지 않는다.

## 6. 한계 · 이슈

- 초기 30여 epoch 실행은 최종 모델에 사용하지 않는다. 중단 기록과 checkpoint는 보존했다.
- `default_credit`보다 입력 행 수가 훨씬 많아 전체 학습 시간은 초기 실행 결과로 예측하지 않는다.
- 공식 sampling은 학습 행 수만 한 번에 생성하므로 fraud 전용 실행기에서 2,048행씩 총 1,167,007행을 생성하도록 연결했다. 학습 모델·복원 함수·diffusion sampler는 공식 코드를 사용한다.

- 완료된 연결 작업: `scripts/run_tabsyn_fraud_background.sh`; 모델별 평가 실행기 `scripts/run_fraud_generator_evaluation.py`. 이전 `scripts/watch_fraud_generator_evaluations.py` 프로세스는 종료됐다.
- wNMIS 조건부 W2는 기존 matched_n 6,099가 TabSyn 합성 fraud 3,758건보다 커서 비복원 추출에 실패했다. 같은 설정의 원본·재시도 모두 실패했으며 전체 W1은 실패 전 저장된 값을 별도로 검증·정리했다.
- Singling-Out은 원본·재시도 모두 Anonymeter/SciPy `x is not within the trust region` 오류로 실패했다. 위험 추정값을 보고하지 않는다.

중단된 VAE의 정확한 종료 원인은 로그에 남아 있지 않다. 공식 코드가 optimizer·scheduler·epoch 상태를 저장하지 않아 best 가중치에서의 재개는 동일 실험으로 볼 수 없다. 따라서 이전 가중치는 보존만 하고 VAE부터 새 실행을 시작했다. 새 실행기는 `scripts/run_tabsyn_fraud_background.sh`이며 `results/tabsyn/fraud_detection/full/background.pid`에서 PID를 확인한다. 이전 평가 감시기의 상태 파일은 더 이상 실행 상태를 나타내지 않는다.

## 7. 다음 단계

- [x] VAE·diffusion 완료, checkpoint 확인, 1,167,007행 생성·무결성 확인.
- [x] EXP-002와 같은 Fidelity·Utility·Privacy 평가 및 3모델 비교표 작성. W2 wNMIS·Singling-Out 결측 명시.

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| 데이터 등록 | `TabSyn/data/Info/fraud_detection_tabsyn.json` |
| 실행기 | `scripts/run_tabsyn_fraud_full.py` |
| 명령 | `nohup setsid bash scripts/run_tabsyn_fraud_background.sh > logs/tabsyn_fraud_background_supervisor.log 2>&1 < /dev/null &` |
| 상태·로그 | `results/tabsyn/fraud_detection/full/status.json`, `logs/tabsyn_fraud_detection_full_restart.log`; 이전 로그는 `logs/tabsyn_fraud_detection_full.log` |
| 합성 출력 목표 | `data/synthetic/fraud_detection/tabsyn_main_1167007.csv` |
