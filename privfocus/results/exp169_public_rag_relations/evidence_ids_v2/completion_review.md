# EXP169 v2 · 근거 ID 재실험 결과

검토: 2026-11-19T19:25:29+09:00
실행: 2026-11-19T19:08:07+09:00 → 2026-11-19T19:22:55+09:00 (총 14.80분)

## 결과

공개14요청 모두 stop 종료, 원문·구조 검증14통과/0실패. 이전4통과/10실패에서 개선됐다. 종료 후 입력/소스hash 및14개 raw→ID해결→원문복사→기존validator 재검증 모두 통과. GPU4 worker/engine 종료, 기존 graphics PID2895만 남음(17MiB).

| 데이터셋 | v1 RAG 원후보 | v1 FULLDOC 원후보 | v2 RAG 후보 | v2 FULLDOC 후보 | v2 검증 |
|---|---:|---:|---:|---:|---|
| adult | 0 | 0 | 0 | 0 | 두 조건 통과 |
| default_credit | 12 | 12 | 12 | 12 | 두 조건 통과 |
| bank_marketing | 5 | 5 | 5 | 5 | 두 조건 통과 |
| shoppers | 5 | 5 | 5 | 5 | 두 조건 통과 |
| magic | 7 | 6 | 8 | 9 | 두 조건 통과 |
| acs_mobility_ca | 12 | 12 | 12 | 12 | 두 조건 통과 |
| california_housing | 4 | 4 | 5 | 5 | 두 조건 통과 |

Adult 빈목록은 기권이며, 후보를 억지로 추가하지 않았다. 나머지 숫자는 합성 성능이나 최종채택관계 수가 아닌 공개 관계 후보 수다.

## 보완 방법

공식문서→빈줄경계의 연속 구간→내용/위치 hash 기반 ID→LLM 관계+근거ID 선택→프로그램이 원문[start:end] 복사→원래 strict validator 적용. 줄바꿈/따옴표/구간연결을 LLM이 재작성하지 않는다. 원문 내용과 검색 corpus/순서, 모델/샘플링/관계기준/DP회계 유지. 기존원응답은 수정하지 않고14조건 전체 신규 실행했다.

CPU29개 adversarial/변조 검사,17개 실제문법/tokenizer 컴파일·parity 검사,18호출 모의 실행 흐름 검사 통과. 실제 GPU 강화 fixture4개도 통과했다.

## 의미 검토에서 남은 문제

원문 추적 가능성을 해결했지만 중요 관계가 입증된 것은 아니다. 모든 validated.json의 semantic_review_passed/approved_for_private_use는 false로 유지했다. 다음은 실제 응답 검토에서 발견한 주의점이다.

- ACS ESR–WKHP: WKHP는 과거12개월의 근로시간인데 현재 취업을 비결측의 필수조건처럼 설명했다. 인용된 정의만으로 그 필수조건을 보장할 수 없다.
- Housing MedInc–HouseAge: 같은 지역의 중앙값이라는 사실만으로 중요한 D 관계가 입증되지 않는다. direct 분류는 과도할 수 있다.
- MAGIC fLength–fAlpha: 같은 타원축의 길이와각도라는 설명은 후보 prior가 될 수 있지만 길이가각도를결정하는 함수제약이 아니다.

이 지적을 이용해 원응답을 고치거나 특정 데이터셋만 재요청/선별하지 않았다. 추론된 후보를 논리제약으로 적용하지 않는다. 전체 의미검토·private후보/protocol 동결 전 DP단계를 시작하지 않는다.

## 비교 한계와 시간

v1 전체 출력 17,699토큰, v2 10,146토큰. 실제14요청 elapsed 합계 22.23→11.15분. 일부 후보집합/설명이 달라졌고 초기화/cache 차이도 있어 이를 통제된 속도개선 결과로 주장하지 않는다. 동일12쌍인 Default RAG의 출력2317→1168토큰,162.14→76.60초는 특정1회 실측이다.

7개 모두 RAG/FULLDOC의 source집합이 같다. MAGIC의 두조건 후보는8/9개, 공통6개이며 ACS는12/12개, 공통10개다. 이는 입력순서/표현에 대한 민감성을 보여줄 수 있고 검색이 새근거를 찾은 효과로 해석할 수 없다.

DP 합성 생성 및 성능 평가는 각각 미시작, 새private질의0. 기존DP회계/대표결과표 변경 없음. 따라서 utility/fidelity/privacy 개선이나SOTA를 주장하는 결과가 아니다.

## 산출물

- inputs_manifest.json 및 run/protocol_public_extraction.json: 동결입력·실행등록
- tests/cpu_validation.json, cpu_worker_flow.json, postrun_revalidation.json: 사전/사후 검사
- run/responses/{dataset}/{RAG,FULLDOC}/: request/raw/assembled/provenance/validated
- completion_comparison.json: 수치·후보집합 대조·의미검토메모
