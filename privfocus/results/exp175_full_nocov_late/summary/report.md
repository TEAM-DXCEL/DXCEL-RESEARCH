# EXP-175 요약 (PT_UNIF 주 비교)

생성 2026-11-22T07:49:20+09:00 KST. 사전 등록 규칙(protocol.json verdict). 이름표는 유의성 주장이 아님.

| 비교 | 좋음/나쁨/구분 안 됨 | 이름표 |
|---|---|---|
| Q1 F_RAG vs FULL (PT_UNIF) | 0/1/20 | R2 |
| Q2 F_NOLATE vs F_RAG (PT_UNIF) | 1/1/19 | R2 |
| Q3 F_NOLATE vs FULL (PT_UNIF) | 2/0/19 | R1 |
| Q4a F_RAG vs PT32 (PT_UNIF) | 11/3/7 | R2 |
| Q4b F_NOLATE vs PT32 (PT_UNIF) | 11/1/9 | R1 |
| Q1 F_RAG vs FULL (PT_MID) | 0/1/20 | R2 |
| Q2 F_NOLATE vs F_RAG (PT_MID) | 1/0/20 | R1 |
| Q3 F_NOLATE vs FULL (PT_MID) | 2/0/19 | R1 |
| Q4a F_RAG vs PT32 (PT_MID) | 11/4/6 | R2 |
| Q4b F_NOLATE vs PT32 (PT_MID) | 11/2/8 | R1 |

판정: `{"Q1_adopt_F_RAG_over_FULL": true, "Q3_adopt_F_NOLATE_over_FULL": true, "Q2_LATE": "not decided (R2): user decision", "final": "user decision (F_RAG or F_NOLATE)"}`

## 5회 평균 (PT_UNIF)

```
                             xgb_cn  xgb_rmse    wsd1    wsd3   spear  mia_cn_max
dataset            cell                                                          
acs_mobility_ca    FULL      0.8713       NaN  0.0112  0.0355  0.0221      0.4972
                   F_NOLATE  0.8706       NaN  0.0111  0.0354  0.0221      0.4976
                   F_RAG     0.8686       NaN  0.0107  0.0344  0.0233      0.4974
                   PT32      0.8727       NaN  0.0092  0.0321  0.0530      0.4975
adult              FULL      0.7562       NaN  0.0128  0.0414  0.0381      0.5125
                   F_NOLATE  0.7598       NaN  0.0128  0.0407  0.0373      0.5113
                   F_RAG     0.7585       NaN  0.0125  0.0405  0.0365      0.5122
                   PT32      0.7520       NaN  0.0130  0.0410  0.0398      0.5109
bank_marketing     FULL      0.3483       NaN  0.0131  0.0423  0.0343      0.5124
                   F_NOLATE  0.3427       NaN  0.0137  0.0433  0.0329      0.5120
                   F_RAG     0.3532       NaN  0.0133  0.0429  0.0346      0.5133
                   PT32      0.3569       NaN  0.0156  0.0487  0.0460      0.5126
california_housing FULL         NaN    0.6744  0.6855  2.0611  0.0526      0.5083
                   F_NOLATE     NaN    0.6755  0.1526  0.4651  0.0480      0.5078
                   F_RAG        NaN    0.6680  0.4735  1.4226  0.0465      0.5071
                   PT32         NaN    0.9828  0.1143  0.3592  0.1321      0.5089
default_credit     FULL      0.4961       NaN  0.0190  0.0599  0.0659      0.5028
                   F_NOLATE  0.5067       NaN  0.0184  0.0598  0.0651      0.5044
                   F_RAG     0.5022       NaN  0.0180  0.0568  0.0687      0.5048
                   PT32      0.4741       NaN  0.0231  0.0737  0.2036      0.5036
magic              FULL      0.9120       NaN  0.0133  0.0528  0.0387      0.5087
                   F_NOLATE  0.9108       NaN  0.0145  0.0548  0.0378      0.5090
                   F_RAG     0.9093       NaN  0.0145  0.0556  0.0387      0.5096
                   PT32      0.9104       NaN  0.0171  0.0768  0.1787      0.5052
shoppers           FULL      0.6026       NaN  0.1052  0.3153  0.0517      0.5068
                   F_NOLATE  0.6299       NaN  0.0854  0.2559  0.0589      0.5068
                   F_RAG     0.6311       NaN  0.0964  0.2891  0.0555      0.5040
                   PT32      0.5279       NaN  0.0934  0.2859  0.2690      0.5071
```
