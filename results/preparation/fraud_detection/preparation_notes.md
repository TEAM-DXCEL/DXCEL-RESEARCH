# 2차 실험 데이터 구조 및 protocol 준비

## 범위

이번 단계는 `fraudTrain.csv`와 `fraudTest.csv`의 구조 분석과 향후 schema/split protocol 제안만 수행했다. 원본 파일을 수정하지 않았고, train/privacy/test split CSV를 생성하지 않았다. XGBoost, TabDiff preprocessing/training, synthetic generation, Fidelity/Utility/Privacy metric은 실행하지 않았다.

## 데이터 구조

| Dataset | Rows | Columns | Fraud count | Fraud proportion | Transaction range | Unique cc_num |
|---|---:|---:|---:|---:|---|---:|
| fraudTrain | 1,296,675 | 23 | 7,506 | 0.578865% | 2019-01-01T00:00:18 ~ 2020-06-21T12:13:37 | 983 |
| fraudTest | 555,719 | 23 | 2,145 | 0.385986% | 2020-06-21T12:14:25 ~ 2020-12-31T23:59:34 | 924 |

두 파일 모두 첫 번째 빈 header column이 pandas에서 `Unnamed: 0`으로 읽혔고, 값은 각 파일에서 0부터 연속하는 row index였다. 따라서 feature로 사용하지 않는다. 결측치와 index를 제외한 hash 기반 중복 row 검사는 각각 fraudTrain `0`건, fraudTest `0`건이었다.

`unix_time`은 `trans_date_trans_time`의 Unix seconds와 정확히 일치하지 않았다. 정확히 일치한 row는 fraudTrain 0/1,296,675, fraudTest 0/555,719였다. Signed difference는 fraudTrain에서 220,838,400~220,924,800초의 두 offset, fraudTest에서 220,924,800초의 offset으로 일정했다. 즉 raw datetime과 중복되는 shifted time encoding으로 보이며, baseline schema에서는 `unix_time`을 제외하는 방향을 제안한다.

## Train/Test overlap

| Feature | Train unique | Test unique | Shared | Train-only | Test-only |
|---|---:|---:|---:|---:|---:|
| merchant | 693 | 693 | 693 | 0 | 0 |
| category | 14 | 14 | 14 | 0 | 0 |
| first | 352 | 341 | 338 | 14 | 3 |
| last | 481 | 471 | 466 | 15 | 5 |
| gender | 2 | 2 | 2 | 0 | 0 |
| street | 983 | 924 | 908 | 75 | 16 |
| city | 894 | 849 | 837 | 57 | 12 |
| state | 51 | 50 | 50 | 1 | 0 |
| zip | 970 | 912 | 897 | 73 | 15 |
| job | 494 | 478 | 475 | 19 | 3 |
| transaction_hour | 24 | 24 | 24 | 0 | 0 |
| transaction_weekday | 7 | 7 | 7 | 0 | 0 |
| transaction_month | 12 | 7 | 7 | 5 | 0 |

`cc_num`은 train/test 각각 983/924개이고, shared card는 908개다. Shared 비율은 train 기준 92.3703%, test 기준 98.2684%다. 반복 transaction 구조가 있으므로 row-level 시간 분할 또는 이후 train/privacy row split에서 같은 cardholder가 양쪽에 존재할 수 있다.

## 제외 검토

| Column | 처리 제안 | 이유 |
|---|---|---|
| `Unnamed: 0` | 제외 | 의미 없는 row index이며 sequential index로 확인됨. |
| `cc_num` | 제외 | card/account direct identifier이자 high-cardinality 식별자. 포함하면 record/card memorization 해석이 오염됨. |
| `first`, `last` | 제외 | 이름 기반 개인정보/identity quasi-identifier. 합성 feature로 사용 시 person-level disclosure 해석이 어려워짐. |
| `street` | 제외 | 주소 기반 quasi-identifier이며 location linkage/privacy attack surface를 키움. |
| `trans_num` | 제외 | transaction-level high-cardinality identifier; 거의 unique record ID 역할. |

원본 column은 삭제하지 않고, 다음 단계에서 생성할 processed experiment data의 schema에서만 제외한다.

## Derived feature 제안

- `transaction_hour`: 0–23 categorical. 시간대의 비선형 관계를 보존하기 위해 categorical로 우선 사용한다.
- `transaction_weekday`: 0–6 categorical. 요일별 pattern을 보존한다.
- `transaction_month`: 1–12 categorical. 계절/월별 pattern을 보존한다.
- `age`: 각 transaction 시점의 `trans_date_trans_time`과 `dob`로 계산한 numerical age를 사용한다. 현재 연도 기준 age를 사용하지 않는다.
- `unix_time`: transaction datetime과 정확히 중복되므로 baseline schema에서 제외한다.

## Proposed feature schema

Numerical: `amt, lat, long, city_pop, merch_lat, merch_long, age`

Categorical: `transaction_hour, transaction_weekday, transaction_month, merchant, category, gender, city, state, zip, job`

Target: `is_fraud`

### Numerical train statistics

| Feature | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
| amt | 1.0000 | 28948.9000 | 70.3510 | 160.3160 |
| lat | 20.0271 | 66.6933 | 38.5376 | 5.0758 |
| long | -165.6723 | -67.9503 | -90.2263 | 13.7591 |
| city_pop | 23.0000 | 2906700.0000 | 88824.4406 | 301956.3607 |
| merch_lat | 19.0278 | 67.5103 | 38.5373 | 5.1098 |
| merch_long | -166.6712 | -66.9509 | -90.2265 | 13.7711 |
| age | 13.0000 | 95.0000 | 45.4969 | 17.3970 |

### High-cardinality check

| Feature | Unique | Min frequency | Singleton categories | Cardinality / rows | Recommendation |
|---|---:|---:|---:|---:|---|
| merchant | 693 | 727 | 0 | 0.000534 | 유지 가능하지만 주의 필요 |
| city | 894 | 7 | 0 | 0.000689 | 유지 가능하지만 주의 필요 |
| zip | 970 | 7 | 0 | 0.000748 | 제외 권장 |
| job | 494 | 7 | 0 | 0.000381 | 유지 가능하지만 주의 필요 |

`merchant` 값에 `fraud_` prefix가 포함되어도 target 정보로 해석하지 않는다. 이는 merchant name/category string의 일부로만 취급하고 target은 `is_fraud`만 사용한다.

현재 제안은 최종 확정이 아니다. `zip`은 location quasi-identifier와 중복성이 커서 제외 권장, `merchant/city/job`은 cardinality 부담과 rare-category/privacy 영향 때문에 유지 가능하지만 주의 필요로 분류했다. 다음 단계에서 최종 schema를 결정한다.

## Proposed split protocol

`fraudTest.csv` 전체는 시간적으로 뒤의 External Real Test 후보로 유지한다. `fraudTrain.csv` 내부에는 `random_state=42`, `stratify=is_fraud`의 90% Real Train / 10% Privacy Holdout row split을 제안한다. 아래 수치는 비율 기반 예상치이며 실제 split CSV는 아직 생성하지 않았다.

| Split | Rows | Fraud | Fraud proportion | Status |
|---|---:|---:|---:|---|
| Real Train | 1,167,007 | 6,755 | 0.5788% | proposal only; no split CSV created |
| Privacy Holdout | 129,668 | 751 | 0.5792% | proposal only; stratified row split, random_state=42 |
| External Real Test | 555,719 | 2,145 | 0.3860% | existing time-based file; not modified |

이 baseline은 record-level memorization/disclosure threat model이다. 동일 `cc_num`의 transaction이 Real Train과 Privacy Holdout 양쪽에 포함될 수 있으므로 person/cardholder-level privacy를 직접 평가하는 split은 아니다. 필요하면 다음 robustness analysis에서 `cc_num` group split을 별도로 검토한다.

## Dataset limitation

이 dataset은 계획 문서의 전제대로 Sparkov 기반 simulated transaction benchmark로 취급한다. 따라서 결과를 실제 금융기관 고객 데이터의 privacy guarantee나 실제 개인 재식별 위험으로 확대 해석하지 않고, statistical fidelity·record-level memorization·disclosure behavior benchmark로 해석한다.

## Decision needed before next step

다음 단계에서 `merchant`, `city`, `zip`, `job` 중 어떤 high-cardinality feature를 최종 TabDiff schema에 남길지 결정해야 한다. 이번 단계에서는 임의로 drop하거나 processed split을 생성하지 않았다.
