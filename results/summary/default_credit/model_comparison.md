# Default of Credit Card Clients — 모델 비교

고정 Real Train 24,300 / Validation 2,700 / External Real Test 3,000; 각 synthetic 24,300행.
TabTreeFormer는 재현성 감사 C 판정으로 보류되어 결과를 추정하지 않는다.

| 지표 | TabPC | TabSyn | TabDiff |
|---|---:|---:|---:|
| Numerical KS Complement ↑ | 0.9922 | 0.9857 | 0.9850 |
| Categorical JSD ↓ | 0.000054 | 0.000426 | 0.000229 |
| wNMIS ↑ | 0.9878 | 0.9850 | 0.9889 |
| Pearson mean absolute difference ↓ | 0.0391 | 0.0234 | 0.0199 |
| SDMetrics Overall ↑ | 0.9892 | 0.9879 | 0.9864 |
| C2ST AUC (target 포함) → 0.5 | 0.8253 | 0.7065 | 0.6451 |
| C2ST AUC (target 제외) → 0.5 | 0.8223 | 0.7042 | 0.6473 |
| TRTR PR-AUC | 0.5618 | 0.5618 | 0.5618 |
| TSTR PR-AUC ↑ | 0.5474 | 0.5485 | 0.5450 |
| PR-AUC retention ↑ | 97.44% | 97.63% | 97.02% |
| TSTR recall ↑ | 0.3479 | 0.3223 | 0.3328 |
| Exact Real Train match ↓ | 9 | 19 | 27 |
| Synthetic duplicate excess ↓ | 4 | 3 | 9 |
| DCR Overfitting Protection ↑ | 0.9959 | 0.9982 | 0.9935 |
| DCR closer to Train % ↓ | 42.73% | 42.86% | 44.07% |
| MIA ROC-AUC → 0.5 | 0.5025 | 0.5020 | 0.5276 |

MIA 95% CI: TabPC 0.4877–0.5167; TabSyn 0.4868–0.5167; TabDiff 0.5132–0.5416

- Utility는 동일한 XGBoost 설정·전처리·threshold=0.5로 비교한다. Test는 최종 평가에만 사용했다.
- C2ST가 0.5에 가까워도 모든 조건부분포가 같다는 뜻은 아니다.
- Privacy의 비회원 대조군은 전용 Holdout이 아니라 이미 Utility에 사용한 External Test 3,000행에서 노출 값과 정확히 같은 6행을 제외한 2,994행이다. DCR/MIA는 formal privacy guarantee가 아니다.
- TabSyn VAE는 고정 Validation을 checkpoint 선택에 사용했다. TabDiff optimizer는 Train만 사용했으며 고정 Validation은 공식 내부 진단용이었다.
- TabDiff 공식 `mode=test`는 best EMA의 24,300행을 저장한 뒤 별도 MLE 진단에서 XGBoost `gpu_hist` 호환성 오류로 종료했다. 저장 CSV를 SHA-256 대조·무결성 검증 후 공통 평가에 사용했고 source·checkpoint·sample은 수정/재생성하지 않았다.

Source summaries: `results/{fidelity,utility,privacy}/default_credit/{tabpc_main,tabsyn_main,tabdiff_main}/summary.json`.
