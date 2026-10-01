# credit_fraud_10k 연구 limitation

- `credit_fraud_10k`는 10,000 rows 규모의 개발용 dataset이다. 이번 결과는 한 dataset과 한 TabDiff checkpoint/synthetic release에 대한 결과다.
- External Real Test의 fraud record는 15건뿐이다. 따라서 TSTR의 threshold-dependent F1, Precision, Recall은 소수 positive sample에 민감하다.
- Conditional Fidelity의 fraud subgroup은 Real 108건, Synthetic 113건으로 작다. Fraud subgroup의 차이는 sample-size limitation과 함께 해석해야 한다.
- 현재 데이터에 name, address, card number, person ID 같은 direct identifier가 없다. Singling-Out과 Linkability은 실제 개인 재식별이 아니라 현재 feature space의 record-level proxy다.
- `is_fraud` Inference는 정상 class 약 98.5% / fraud class 약 1.5%의 심한 imbalance 영향을 받는다. Main과 Control 차이는 작았고, privacy risk 95% CI는 [0, 1]로 매우 넓어 명확한 training-specific inference leakage 증거로 해석하지 않는다.
- `is_fraud`는 의료·소득·신원 속성과 같은 직접적인 민감 개인정보가 아니라 fraud classification target이다. Inference 결과는 target-attribute leakage proxy로 제한된다.
- SDMetrics default Column Pair Trends가 NaN이므로 Overall Quality 0.991440은 전체 multivariate fidelity를 완전하게 대표하지 않는다. threshold=0 diagnostic은 보조 결과다.
- DCR, Singling-Out, Linkability, Inference는 서로 다른 privacy risk proxy이며 formal differential privacy guarantee가 아니다. 서로를 하나의 score로 결합하지 않았다.
- 더 큰 dataset, 더 많은 fraud positive sample, 여러 dataset과 여러 synthetic model/checkpoint에서 재현 검증이 필요하다.
