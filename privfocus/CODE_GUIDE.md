# 코드와 실험 번호를 이해하기 위한 안내

번호는 연구 과정의 추적용 식별자입니다. 번호가 다르다고 모두 최종 모델에 사용되는 것은 아닙니다.

| 연구 식별자 | 역할 | 핵심 코드 |
|---|---|---|
| EXP175 | 최종 조합: 특수값 + 전체 행 PrivTree + 해상도 선택 + RAG LATE, Coverage/Defer 제거 | [실행 진입점](scripts/exp175_entry.py), [조건 전환·검증](scripts/exp175_common.py) |
| EXP170 | 특수값 행을 빼지 않고 전체 행으로 PrivTree를 구성하는 DP 표현 | [전처리 release](scripts/exp170_atoms.py) |
| EXP168 | 특수값 후보의 DP 빈도 선택과 전용 상태 인코딩·복원 | [특수값 처리](scripts/exp168_atoms.py), [공유 생성 진입점](scripts/exp168_entry.py) |
| EXP165 | 관계와 측정 해상도(32·16·8)를 함께 선택하는 AIM | [ResolutionAIM](scripts/exp165_mechanism.py) |
| EXP169 v2 | 공개 문서 검색·근거 ID 기반 LLM 후보 생성·검증 | [공개 입력](scripts/exp169_public_rag.py), [BM25+BGE-M3](scripts/exp169_hybrid.py), [프롬프트·검증](scripts/exp169_evidence_ids_v2.py), [LLM 실행](scripts/exp169_evidence_ids_v2_worker.py) |
| EXP171 B | 검증된 RAG 47쌍을 생성기에 연결한 선행 비교 | [관계 목록 출처](results/exp171_nocov_manual_vs_rag/B/protocol.json) |
| EXP149 | 공통 PrivTree·평가 도구와 AIM+PrivTree 비교 기준 | [평가기](scripts/exp149_evaluate.py), [공개 fixture](scripts/exp149_release.py) |
| EXP119·120 | 구간 정보 손실 및 AIM 선택 비용에 관한 진단 | experiments/ 안의 해당 기록 |

## 실제 실행 흐름

`exp175_entry.generate` → `exp175_common.patch` → `exp168_entry.generate` → `ResolutionAIM.run` → LATE → Private-PGM 적합·표본 추출 → `exp168_atoms.decode`.

EXP175의 실제 실행에서는 데이터셋·반복별 EXP170 DP 전처리 release를 재사용했습니다. 따라서 기존 release 경로를 참조합니다. 신규 데이터에는 새 DP 전처리가 필요합니다.

`ResolutionAIM`의 기반 클래스에는 Coverage·Defer 기능이 존재하지만 최종 조건에서는 둘 다 꺼져 있습니다. 이전 코드 전체의 기능과 실제 최종 설정을 혼동하지 않아야 합니다.

## LLM·RAG의 입력과 출력

- 입력: 공개 열 이름·타입·정의, 공개 문서 근거 조각.
- 모델: Qwen/Qwen3.5-27B-FP8; 검색 BM25 + BAAI/bge-m3, RRF(k=60).
- 출력: 비목표 열의 관계쌍, 문서 관계 유형, 제안 이유, direct/inference, 순위, evidence_ids. 최대 12쌍, 0쌍 허용.
- 검증: 열 존재·target 제외·중복·워크로드·근거 ID·인용 범위를 검사합니다. v2는 근거 ID를 원문 구간에 연결해 인용문 재작성 오류를 방지합니다.
- 시점: 생성 전에 47쌍을 고정합니다. AIM 종료 뒤 새 후보를 추출하는 것이 아닙니다.
- LATE: 이미 측정한 쌍을 제외하고 모델 크기 한도 안에서만 예약 예산으로 측정합니다. 남은 모든 관계를 보장하는 기능은 아닙니다.

원본 동결 소스는 역사적 파일명과 경로로 보존합니다. 읽기 편한 설명을 위해 구현을 다시 작성하거나 DP 회계를 변경하지 않았습니다.
