# credit_fraud_10k 핵심 연구 관찰

이번 문서는 이미 완료된 결과 파일만 집계한 통합 요약이다. 새로운 모델 학습, synthetic generation, attack, 또는 fidelity/utility/privacy 평가를 실행하지 않았다.

1. 전체 population 수준의 marginal 결과는 유사하게 관찰됐다. 평균 numerical KS Complement는 0.989372였고, categorical 5개(`is_fraud` 포함)의 평균 JSD는 0.000190이었다. SDMetrics Column Shapes는 0.991440이었다.

2. 대부분의 pairwise dependency 차이는 작게 관찰됐다. Pearson 평균 absolute difference는 0.011256, Spearman은 0.009347, Cramér's V는 0.009714였다. 가장 큰 fraud-feature association 차이는 `location_mismatch ↔ is_fraud`의 0.031820이었다.

3. Fraud subgroup에서는 conditional 차이가 normal subgroup보다 크게 관찰됐다. Fraud subgroup의 평균 numerical KS Complement는 0.891921, normal subgroup은 0.989753이었다. Fraud subgroup에서 `amount` KS Complement가 0.852507로 가장 낮았고, `transaction_hour` JSD가 0.059987로 가장 컸다. `merchant_category=Food` proportion difference는 0.082678, `location_mismatch`는 0.067191이었다.

4. TSTR utility는 TRTR보다 낮게 관찰됐다. PR-AUC는 0.995833에서 0.781041로 감소했고 retention은 78.431%였다. Recall은 0.733333에서 0.533333으로 감소했으며 FN은 4건에서 7건으로 증가했다. Conditional fidelity 차이와 utility 감소는 함께 관찰됐지만, 전자가 후자의 원인이라고 단정하지 않는다.

5. Privacy 지표는 서로 다른 위험을 보여준다. DCR Overfitting Protection은 0.906200이었지만 DCR Baseline Protection은 0.279296이었다. 3-column Singling-Out risk는 0.225071로 관찰됐고, Linkability risk는 0.000000이었다. Inference에서 main/control 성공률은 각각 0.990234/0.984279로 비슷했으며 risk CI는 [0, 1]로 매우 넓었다.

SDMetrics 기본 Column Pair Trends는 모든 pair가 default threshold를 충족하지 않아 NaN이었다. 따라서 default Overall Quality 0.991440은 사실상 Column Shapes 0.991440만 반영하며, threshold=0의 0.973790은 별도 diagnostic으로만 해석했다.

Fidelity, Utility, Privacy 결과는 하나의 종합 score로 합치지 않았다.
