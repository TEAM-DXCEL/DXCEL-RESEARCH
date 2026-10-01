# EXP-014 · fraud_detection — TabPC와 기존 TabDiff 비교

| 항목 | 내용 |
|---|---|
| **기간** | 2026-09-29 ~ 2026-10-01 |
| **상태** | ✅ TabPC 평가 완료(13개 단계), Singling-Out 결측 · 3모델 비교 완료 |
| **데이터셋** | EXP-002 Sparkov `fraud_detection`, 원래 Real Train 1,167,007행 |
| **생성 모델** | TabPC, `default_credit`의 공식 `pc_sota` 설정을 fraud 전용 실행기에서 명시적으로 재현 |
| **평가 모델** | XGBoost (TRTR / TSTR / C2ST) |
| **평가 축** | Fidelity · Utility · Privacy |
| **한 줄 결론** | TabPC는 TabDiff보다 marginal은 가깝지만 관계·전체 품질은 낮다(C2ST 0.799 vs 0.605, SDMetrics 0.892 vs 0.948). TSTR PR-AUC 0.7474(Real 기준 0.8016, 유지율 93.2%). Singling-Out은 오류로 결측. |

## 1. 왜 했나

EXP-002의 TabDiff 결과와 같은 Sparkov 분할·스키마·평가 조건에서 TabPC를 비교한다. `김영석/checklist/FRAUD_DETECTION_TABPC_TABSYN_CHECKLIST.md`에 세부 완료 기준이 있다.

## 2. 설정 한눈에 보기

| Split | 행 수 | Fraud | 용도 |
|---|---:|---:|---|
| Real Train | 1,167,007 | 6,755 | TabPC 입력 pool, TRTR 학습 |
| ↳ 실제 학습분 | 1,050,306 | 6,099 | TabDiff와 같은 행 구성원; Fidelity·Privacy 기준 |
| ↳ 내부 validation | 116,701 | 656 | checkpoint 선택 |
| Privacy Holdout | 129,668 | 751 | Privacy control |
| External Real Test | 555,719 | 2,145 | Utility 최종 평가 |
| Synthetic 생성 | 1,167,007 | 6,752 | 생성 결과 |

- 스키마: 수치형 7개, 범주형 9개, target `is_fraud`. EXP-002의 제외 컬럼과 동일.
- TabPC 입력 pool은 TabDiff의 `train.csv` + `test.csv`를 float32 수치 직렬화 후 seed 42의 공식 90/10 permutation에 맞춰 순서만 바꿨다. 준비 단계와 실제 학습 호출에서 permutation SHA-256 `b08e43cc…d612`가 일치했다.
- 모델: chow-liu-tree, CP, input·sum units 512, RAdam lr 0.1, batch 512, 최대 150 epoch, patience 10, ReduceLROnPlateau, seed 42. 전처리는 공식 `pc_sota` 구성과 같고 전체 입력 pool에 fit한다. 공식 저장소 source는 수정하지 않았다.
- 비교 평가: EXP-002의 External Test, Privacy Holdout, XGBoost·C2ST·DCR·Anonymeter 설정 재사용. TabDiff Singling-Out 실패는 결측으로 취급. 모델별 출력 경로는 `scripts/run_fraud_generator_evaluation.py`에서 분리한다.
- TabPC 공식 기본 설정처럼 전처리와 chow-liu 구조 계산은 Train+Validation pool을 본다. gradient 학습은 고정 Train 1,050,306행이며 이 노출 범위 차이를 비교표에 기록한다.

## 3. 한 일

| 날짜 | 단계 | 결과 위치 | 상태 |
|---|---|---|:---:|
| 2026-09-29 | 입력 등록·행 구성원 및 범주 감사 | `results/tabpc/fraud_detection/preparation.json` | ✅ |
| 2026-09-29 | 첫 실행: CirKit import 경로 누락으로 학습 전 중단 | `results/tabpc/fraud_detection/full/status.json` | ❌ |
| 2026-09-29 | 실행기 import 경로 수정, GPU 0 재실행; 공식 split SHA-256 확인. 86 epoch 조기 종료, best epoch 83, 합성 1,167,007행 생성·기본 무결성 통과 | `results/tabpc/fraud_detection/full/attempt2/status.json`, `logs/tabpc_fraud_detection_attempt2.log` | ✅ |

## 4. 결과

학습 3,062초, 최종 86 epoch, best validation loss 21.1503795 (epoch 83). 체크포인트 `TabPC/artifacts/fraud_detection_full/attempt2/model/torch_circuit.pth`. 합성 CSV `data/synthetic/fraud_detection/tabpc_main_best_1167007.csv`는 1,167,007행 × 17열이며 `results/tabpc/fraud_detection/full/attempt2/comprehensive_integrity.json`에서 NaN/Inf, 범주·target 오류, 내부 중복, 수치 범위 이탈이 모두 0건이다. 생성 fraud 6,752건(약 0.579%). TabPC 공통 평가 14개 단계 중 13개 결과가 완료됐다(`results/tabpc/fraud_detection/evaluation/combined_status.json`). Fidelity: wNMIS 0.90523, SDMetrics 기본 Overall 0.89202(임계값 0 진단 0.95068과 구분), XGBoost C2ST ROC-AUC 0.79939(target 제외 0.80510). Utility TSTR PR-AUC 0.747386, TRTR 0.801597, 유지율 93.24%; ROC-AUC 0.990311, F1 0.705385, Precision 0.813147, Recall 0.622844, Balanced Accuracy 0.811145. Exact match는 실제 학습 행과 0건, DCR Overfitting Protection은 0.9791, DCR Baseline Protection은 0.61954. Linkability risk 점추정은 0 (95% CI 0–0.0054), Inference risk 점추정은 0 (95% CI 0–0.8242)으로 Inference 구간이 넓다. Singling-Out은 두 번 모두 같은 SciPy 오류로 결측이다. 별도 확장 MIA ROC-AUC 0.5070 [0.4927, 0.5214], TPR@FPR ≤1% 1.00%, ≤5% 5.20% (`results/privacy/fraud_detection/tabpc/mia/summary.json`).

## 5. 관찰 · 해석

실제 학습분·validation 행 구성원은 준비 및 공식 학습 분할에서 일치했다. 완료된 동일 정의 지표를 아래에 적는다. TabSyn과의 최종 3모델 비교는 `results/summary/fraud_detection/model_comparison_final.md`에 기록했다.

| 지표 | TabDiff (EXP-002) | TabPC | 방향 |
|---|---:|---:|:---:|
| 수치형 KS Complement 평균 | 0.98665 | 0.99740 | ↑ |
| 범주형 feature JSD 평균 | 0.000428 | 0.000039 | ↓ |
| Cramér's V 평균 절대 차이 | 0.02940 | 0.05606 | ↓ |
| fraud 그룹 수치형 KS Complement 평균 | 0.9416 | 0.96717 | ↑ |
| TSTR PR-AUC | 0.7635 | 0.74739 | ↑ |
| DCR Overfitting Protection | 0.9684 | 0.9791 | ↑ |
| wNMIS (full W1) | 0.94377 | 0.90523 | ↑ |
| SDMetrics 기본 Overall | 0.9479 | 0.89202 | ↑ |
| XGBoost C2ST ROC-AUC | 0.6052 | 0.79939 | →0.5 |
| DCR Baseline Protection | 0.5849 | 0.61954 | ↑ |

TabPC는 marginal 수치가 더 가깝지만 범주형 관계의 평균 오차와 C2ST 구분 가능성은 더 크다. 특히 `city`–`job` Cramér's V 차이가 0.587이다. 이는 관찰이며 원인에 대한 단정은 아니다. 출처는 `results/fidelity/fraud_detection/tabpc/`와 `results/utility/fraud_detection/tabpc/tstr/`의 CSV다.

## 6. 한계 · 이슈

- 첫 실행의 import 오류 기록을 보존했다. 두 번째 실행에서만 학습이 시작됐다.
- 117만 행과 고카디널리티 범주 때문에 `default_credit`의 학습 시간은 이번 실험의 예상치가 아니다.
- 첫 공통 평가의 Marginal·Pairwise·Conditional·SDMetrics는 TabDiff 생성 fraud 11,633건을 고정 검사하여 TabPC 6,752건에서 중단됐다. wNMIS는 잘못된 환경에서 SDV import 오류가 났다. 지표 정의·seed는 유지하고 모델별 실제 생성 건수 검증 및 TabPC 환경 실행으로 수정했다. 실패 로그를 보존하고 해당 단계만 재시도해 모두 완료했다.
- Anonymeter Singling-Out은 두 차례 모두 univariate 단계에서 SciPy `ValueError: x is not within the trust region`으로 실패했다. TabPC·TabDiff 둘 다 성공 수치 없이 결측으로 유지한다.

## 7. 다음 단계

- [x] 전체 학습·best checkpoint·1,167,007행 생성·기본 무결성 확인.
- [x] TabPC Fidelity·Utility·Privacy 13개 지표 완료; Singling-Out 오류를 결측으로 기록.
- [x] TabSyn 완료 후 3모델 최종 비교표와 해석 작성. `results/summary/fraud_detection/model_comparison_final.md` 참조.

## 8. 재현 정보

| 항목 | 값 |
|---|---|
| 실행기 | `scripts/prepare_tabpc_fraud_detection.py`, `scripts/run_tabpc_fraud_full.py` |
| 재실행 명령 | `CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=42 DXCEL_RUN_ID=attempt2 /home/youngseok3/.conda/envs/tabpc/bin/python -u scripts/run_tabpc_fraud_full.py` |
| 상태·로그 | `results/tabpc/fraud_detection/full/attempt2/status.json`, `logs/tabpc_fraud_detection_attempt2.log` |
| 합성 출력 목표 | `data/synthetic/fraud_detection/tabpc_main_best_1167007.csv` |

