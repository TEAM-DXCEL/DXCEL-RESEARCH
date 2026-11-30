# 기존 공개 수동 관계와 LLM+RAG 후보 비교

비교: 2026-11-19T19:36:30+09:00

## 무엇을 비교했는가

7개 실제 schema.json의 중요관계 그래프 필드는 없다. 스키마는 열명/타입/범위/범주/target 등을 정의한다. 별도 workload.json의2way pairs는 측정가능후보공간이며 중요관계 정답 목록이 아니다. 여기서 기존은 EXP165 protocol.documentation_pairs(공식문서 기반 수동 shortlist)다.

LLM+RAG는 v2 RAG 조건, FULLDOC는 동일LLM에 전체공식문서를 주는 대조조건이다. SCHEMA-only LLM은 아직 실행하지 않았다. LLM 입력에 기존수동목록/실제행/상관통계/성능결과를 주지 않았다.

아래 pair는 무방향이다. 공통+미선정=기존목록, 공통+새제안=새 후보목록이다. 새제안은 기존수동목록에 없었다는 의미로, 중요성/통계적의존성/신규발견을 뜻하지 않는다. LATE에서 실제측정한목록도 아니다.

## 개수 요약

| 데이터셋 | 기존 수동 | LLM+RAG | 공통 | 새 제안 | 기존 중 미선정 |
|---|---:|---:|---:|---:|---:|
| adult | 2 | 0 | 0 | 0 | 2 |
| default_credit | 11 | 12 | 5 | 7 | 6 |
| bank_marketing | 4 | 5 | 3 | 2 | 1 |
| shoppers | 4 | 5 | 4 | 1 | 0 |
| magic | 5 | 8 | 3 | 5 | 2 |
| acs_mobility_ca | 8 | 12 | 6 | 6 | 2 |
| california_housing | 3 | 5 | 2 | 3 | 1 |
| 합계 | 37 | 47 | 23 | 24 | 14 |

## adult — 기존 2개 → RAG 0개

| 구분 | 컬럼 쌍 |
|---|---|
| 공통 | 없음 |
| 새 제안 | 없음 |
| 기존 중 이번에 미선정 | `marital-status` ↔ `relationship` |
| 기존 중 이번에 미선정 | `relationship` ↔ `sex` |

| RAG 순위 | LLM이 제안한 전체 관계 | 분류 | 근거 성격 |
|---:|---|---|---|
| — | 빈 목록(기권) | — | — |

## default_credit — 기존 11개 → RAG 12개

| 구분 | 컬럼 쌍 |
|---|---|
| 공통 | `BILL_AMT1` ↔ `BILL_AMT2` |
| 공통 | `BILL_AMT2` ↔ `BILL_AMT3` |
| 공통 | `BILL_AMT3` ↔ `BILL_AMT4` |
| 공통 | `BILL_AMT4` ↔ `BILL_AMT5` |
| 공통 | `BILL_AMT5` ↔ `BILL_AMT6` |
| 새 제안 | `PAY_0` ↔ `PAY_2` |
| 새 제안 | `PAY_2` ↔ `PAY_3` |
| 새 제안 | `PAY_3` ↔ `PAY_4` |
| 새 제안 | `PAY_4` ↔ `PAY_5` |
| 새 제안 | `PAY_5` ↔ `PAY_6` |
| 새 제안 | `PAY_AMT1` ↔ `PAY_AMT2` |
| 새 제안 | `PAY_AMT2` ↔ `PAY_AMT3` |
| 기존 중 이번에 미선정 | `PAY_0` ↔ `PAY_AMT1` |
| 기존 중 이번에 미선정 | `PAY_2` ↔ `PAY_AMT2` |
| 기존 중 이번에 미선정 | `PAY_3` ↔ `PAY_AMT3` |
| 기존 중 이번에 미선정 | `PAY_4` ↔ `PAY_AMT4` |
| 기존 중 이번에 미선정 | `PAY_5` ↔ `PAY_AMT5` |
| 기존 중 이번에 미선정 | `PAY_6` ↔ `PAY_AMT6` |

| RAG 순위 | LLM이 제안한 전체 관계 | 분류 | 근거 성격 |
|---:|---|---|---|
| 1 | `PAY_0` ↔ `PAY_2` | T | direct |
| 2 | `PAY_2` ↔ `PAY_3` | T | direct |
| 3 | `PAY_3` ↔ `PAY_4` | T | direct |
| 4 | `PAY_4` ↔ `PAY_5` | T | direct |
| 5 | `PAY_5` ↔ `PAY_6` | T | direct |
| 6 | `BILL_AMT1` ↔ `BILL_AMT2` | T | direct |
| 7 | `BILL_AMT2` ↔ `BILL_AMT3` | T | direct |
| 8 | `BILL_AMT3` ↔ `BILL_AMT4` | T | direct |
| 9 | `BILL_AMT4` ↔ `BILL_AMT5` | T | direct |
| 10 | `BILL_AMT5` ↔ `BILL_AMT6` | T | direct |
| 11 | `PAY_AMT1` ↔ `PAY_AMT2` | T | direct |
| 12 | `PAY_AMT2` ↔ `PAY_AMT3` | T | direct |

## bank_marketing — 기존 4개 → RAG 5개

| 구분 | 컬럼 쌍 |
|---|---|
| 공통 | `pdays` ↔ `previous` |
| 공통 | `previous` ↔ `poutcome` |
| 공통 | `day` ↔ `month` |
| 새 제안 | `campaign` ↔ `previous` |
| 새 제안 | `housing` ↔ `loan` |
| 기존 중 이번에 미선정 | `pdays` ↔ `poutcome` |

| RAG 순위 | LLM이 제안한 전체 관계 | 분류 | 근거 성격 |
|---:|---|---|---|
| 1 | `day` ↔ `month` | T | direct |
| 2 | `campaign` ↔ `previous` | M | direct |
| 3 | `pdays` ↔ `previous` | T | inference |
| 4 | `housing` ↔ `loan` | M | inference |
| 5 | `previous` ↔ `poutcome` | D | inference |

## shoppers — 기존 4개 → RAG 5개

| 구분 | 컬럼 쌍 |
|---|---|
| 공통 | `Administrative` ↔ `Administrative_Duration` |
| 공통 | `Informational` ↔ `Informational_Duration` |
| 공통 | `ProductRelated` ↔ `ProductRelated_Duration` |
| 공통 | `SpecialDay` ↔ `Month` |
| 새 제안 | `Month` ↔ `Weekend` |
| 기존 중 이번에 미선정 | 없음 |

| RAG 순위 | LLM이 제안한 전체 관계 | 분류 | 근거 성격 |
|---:|---|---|---|
| 1 | `Administrative` ↔ `Administrative_Duration` | M | direct |
| 2 | `Informational` ↔ `Informational_Duration` | M | direct |
| 3 | `ProductRelated` ↔ `ProductRelated_Duration` | M | direct |
| 4 | `Month` ↔ `Weekend` | T | inference |
| 5 | `SpecialDay` ↔ `Month` | T | inference |

## magic — 기존 5개 → RAG 8개

| 구분 | 컬럼 쌍 |
|---|---|
| 공통 | `fConc` ↔ `fConc1` |
| 공통 | `fLength` ↔ `fWidth` |
| 공통 | `fM3Long` ↔ `fM3Trans` |
| 새 제안 | `fLength` ↔ `fAsym` |
| 새 제안 | `fLength` ↔ `fM3Long` |
| 새 제안 | `fWidth` ↔ `fM3Trans` |
| 새 제안 | `fLength` ↔ `fAlpha` |
| 새 제안 | `fAsym` ↔ `fDist` |
| 기존 중 이번에 미선정 | `fSize` ↔ `fConc` |
| 기존 중 이번에 미선정 | `fSize` ↔ `fConc1` |

| RAG 순위 | LLM이 제안한 전체 관계 | 분류 | 근거 성격 |
|---:|---|---|---|
| 1 | `fLength` ↔ `fWidth` | D | direct |
| 2 | `fConc` ↔ `fConc1` | D | direct |
| 3 | `fM3Long` ↔ `fM3Trans` | D | direct |
| 4 | `fLength` ↔ `fAsym` | D | inference |
| 5 | `fLength` ↔ `fM3Long` | D | inference |
| 6 | `fWidth` ↔ `fM3Trans` | D | inference |
| 7 | `fLength` ↔ `fAlpha` | D | inference |
| 8 | `fAsym` ↔ `fDist` | D | inference |

## acs_mobility_ca — 기존 8개 → RAG 12개

| 구분 | 컬럼 쌍 |
|---|---|
| 공통 | `DIS` ↔ `DEAR` |
| 공통 | `DIS` ↔ `DEYE` |
| 공통 | `DIS` ↔ `DREM` |
| 공통 | `COW` ↔ `ESR` |
| 공통 | `ESR` ↔ `JWMNP` |
| 공통 | `AGEP` ↔ `GCL` |
| 새 제안 | `ESR` ↔ `WKHP` |
| 새 제안 | `AGEP` ↔ `SCHL` |
| 새 제안 | `AGEP` ↔ `ESR` |
| 새 제안 | `AGEP` ↔ `WKHP` |
| 새 제안 | `AGEP` ↔ `MIL` |
| 새 제안 | `AGEP` ↔ `DREM` |
| 기존 중 이번에 미선정 | `CIT` ↔ `NATIVITY` |
| 기존 중 이번에 미선정 | `MAR` ↔ `RELP` |

| RAG 순위 | LLM이 제안한 전체 관계 | 분류 | 근거 성격 |
|---:|---|---|---|
| 1 | `DIS` ↔ `DEAR` | D | inference |
| 2 | `DIS` ↔ `DEYE` | D | inference |
| 3 | `DIS` ↔ `DREM` | D | inference |
| 4 | `COW` ↔ `ESR` | D | inference |
| 5 | `ESR` ↔ `WKHP` | D | inference |
| 6 | `ESR` ↔ `JWMNP` | D | inference |
| 7 | `AGEP` ↔ `SCHL` | D | inference |
| 8 | `AGEP` ↔ `ESR` | D | inference |
| 9 | `AGEP` ↔ `WKHP` | D | inference |
| 10 | `AGEP` ↔ `MIL` | D | inference |
| 11 | `AGEP` ↔ `DREM` | D | inference |
| 12 | `AGEP` ↔ `GCL` | D | inference |

## california_housing — 기존 3개 → RAG 5개

| 구분 | 컬럼 쌍 |
|---|---|
| 공통 | `AveRooms` ↔ `AveBedrms` |
| 공통 | `Latitude` ↔ `Longitude` |
| 새 제안 | `AveRooms` ↔ `AveOccup` |
| 새 제안 | `AveBedrms` ↔ `AveOccup` |
| 새 제안 | `MedInc` ↔ `HouseAge` |
| 기존 중 이번에 미선정 | `Population` ↔ `AveOccup` |

| RAG 순위 | LLM이 제안한 전체 관계 | 분류 | 근거 성격 |
|---:|---|---|---|
| 1 | `AveRooms` ↔ `AveBedrms` | D | direct |
| 2 | `AveRooms` ↔ `AveOccup` | D | direct |
| 3 | `AveBedrms` ↔ `AveOccup` | D | direct |
| 4 | `Latitude` ↔ `Longitude` | D | direct |
| 5 | `MedInc` ↔ `HouseAge` | D | direct |

## FULLDOC와 RAG의 차이

| 데이터셋 | RAG에만 있음 | FULLDOC에만 있음 |
|---|---|---|
| adult | 없음 | 없음 |
| default_credit | 없음 | 없음 |
| bank_marketing | 없음 | 없음 |
| shoppers | 없음 | 없음 |
| magic | `fLength` ↔ `fAlpha`; `fAsym` ↔ `fDist` | `fSize` ↔ `fConc`; `fSize` ↔ `fConc1`; `fAlpha` ↔ `fDist` |
| acs_mobility_ca | `AGEP` ↔ `DREM`; `AGEP` ↔ `GCL` | `CIT` ↔ `NATIVITY`; `AGEP` ↔ `PINCP` |
| california_housing | 없음 | 없음 |

7개 모두 검색된문서집합과전체문서집합이같다. MAGIC/ACS 차이는 검색이새근거를찾은효과로해석하지않는다. RAG/FULLDOC 입력순서·표현 등에 민감한 결과일 수 있다.

## 의미검토 주의점

- 원문·형식 검증은14/14 통과했지만 관계의중요성·진실성은별도다. semantic_review_passed/approved_for_private_use는전부false다.
- ACS ESR–WKHP: 현재취업상태를과거12개월근로시간 비결측의필수조건처럼 설명한 주장은 문서만으로 성립하지 않는다.
- ACS의AGEP 도메인은연구자가미리정한19–34세다. AGE P 관련 새후보 중SCHL(<3세), ESR/WKHP(<16세), MIL(<17세), DREM(<5세)의N/A 경계만으로선정한이유는현재공개나이도메인에맞지않는다. 이 사실은각pair가통계적으로무관하다는증명은아니다.
- Housing MedInc–HouseAge는같은지역중앙값이라는것만으로중요한관계가보장되지않는다.
- MAGIC의공통기하개념/D분류를수학적결정제약으로해석하지않는다.

이번비교는저장된응답을그대로대조했다. 누락된기존관계를임의추가하거나새후보를사후수정하지않았고DP/대표결과표수정없음.
