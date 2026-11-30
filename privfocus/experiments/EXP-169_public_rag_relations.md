---
metadata_schema_version: 1
experiment_id: EXP-169
title: "EXP165 위 공개 문서·LLM 기반 LATE 관계 후보 자동화"
performer: null
created_at: "2026-11-19T13:12:00+09:00"
design_status: draft
objective: "공개 문서만으로 수동 관계 목록을 자동화하고 동일 DP 예산에서 유용한 누락 관계를 보완할 수 있는지 검증"
change_reason: "사용자 요청: 입력·검색·관계 추출을 단계별로 구현하고 오류 검증 뒤 진행"
lineage:
  previous_experiment_ids: [EXP-165]
  relations:
    - {experiment_id: EXP-165, condition_id: PTRES, relation_type: followup, evidence_ref: "experiments/PLAN-20261118_EXP165_open_RAG_relations.md"}
changes:
  - {condition_id: RAG, parameter: documentation_pairs, before: "공개 문서 기반 수동 목록", after: "공개 스키마·문서 검색·LLM 근거 후보, 최대 측정수 대조 포함", reason: "수동 선택 자동화", evidence_ref: "사용자 2026-11-19 단계별 진행 요청"}
datasets:
  - {dataset_id: adult, dataset_version: "기존 공개 스키마", split_id: "EXP-022", preprocessing_version: "EXP-165 유지 예정"}
  - {dataset_id: default_credit, dataset_version: "기존 공개 스키마", split_id: "EXP-022", preprocessing_version: "EXP-165 유지 예정"}
  - {dataset_id: bank_marketing, dataset_version: "기존 공개 스키마, bank-full 버전", split_id: "EXP-114", preprocessing_version: "EXP-165 유지 예정"}
  - {dataset_id: shoppers, dataset_version: "기존 공개 스키마", split_id: "EXP-114", preprocessing_version: "EXP-165 유지 예정"}
  - {dataset_id: magic, dataset_version: "기존 공개 스키마", split_id: "EXP-114", preprocessing_version: "EXP-165 유지 예정"}
  - {dataset_id: acs_mobility_ca, dataset_version: "2018 1-year CA PUMS", split_id: "EXP-114", preprocessing_version: "EXP-165 유지 예정"}
  - {dataset_id: california_housing, dataset_version: "sklearn 평균 변수 구성", split_id: "EXP-114", preprocessing_version: "EXP-165 유지 예정"}
conditions:
  - condition_id: PUBLIC_PREP
    model: "BM25 + 공식 BGE-M3 CPU ONNX; Qwen tokenizer 사전 검사"
    config_ref: results/exp169_public_rag_relations/registration.json
    planned_repetitions: null
    planned_dp: {epsilon: null, delta: null, note: "공개 입력 준비, 새 DP 질의 없음"}
baselines:
  - {baseline_id: PTRES, experiment_id: EXP-165, condition_id: PT_UNIF, dataset_id: null, selection_reason: "사용자와 합의한 고정 기본 방법", source_ref: results/exp165_privtree_resolution_selection/protocol.json}
evaluation:
  protocol_id: "공개 준비 검사; private 비교 설계는 후보 동결 전 확정"
  protocol_ref: results/exp169_public_rag_relations/registration.json
  baseline_comparisons: []
versions:
  execution_code_commit: null
  frozen_source_manifest_ref: results/exp169_public_rag_relations/inputs_manifest.json
artifacts:
  results_root: results/exp169_public_rag_relations
  run_manifest_ref: results/exp169_public_rag_relations/status.json
  completion_ref: null
  execution_logs_pattern: results/exp169_public_rag_relations/logs/*
---

# EXP169 · 공개 문서 기반 관계 후보 자동화

## 1. 목적과 실행 범위

사용자 요청(2026-11-19 KST): "너말대로 진행하고싶은데 단계별로 진행해줘. 절대 오류 있으면안되고 실수없이 진행해".
이 요청으로 단계별 구현·검증을 진행한다. 추가 확인 질문을 실행 조건으로 만들지 않는다. 다만 각 단계 검증을 통과하기 전 다음 단계로 넘어가지 않는다.

기본 방법은 EXP165로 고정한다. 다른 대화에서 실행 중인 EXP168·MargNet 등은 그대로 둔다. EXP165/164/149, DP 회계, 기존 입력·동결 소스, 수동 목록 및 대표 결과표는 수정하지 않는다.

## 2. 단계와 통과 조건

1. **공개 입력 준비**: 7개 실제 공개 스키마, 실제 workload와 이름 대조, 공식 변수 문서, 원문 SHA/URL, 정확한 문서 조각 위치. Train/Holdout/Test/합성 CSV·평가 결과·수동 관계 목록은 입력에 사용하지 않는다.
2. **공개 CPU 검증**: BM25 + BGE-M3/RRF, Qwen 실제 tokenizer·chat template 토큰 길이, 가상 문서 의미 sanity, 출력 validator의 없는 열·중복·target·없는 근거·인용 불일치 거부. 구조 통과를 의미 타당성 통과로 간주하지 않는다.
3. **GPU 공개 시험**: 소유·사용이 확인된 빈 GPU 한 개에서만 Qwen 적재·JSON·truncation·runtime parity 검사. 현재 모든 GPU 점유·소유 확인 불가로 새 실행 대기. 상주 자동 실행기는 두지 않는다.
4. **후보 생성·검토·동결**: 같은 prompt 전역 적용, 근거 없는 후보는 기권, 실제 측정수 차이 기록. 수동 목록은 gold graph가 아니며 LLM에 제공하지 않는다. 의미 검토 후 후보·순위·설정 동결, private 결과로 prompt를 고르지 않는다.
5. **DP 성분 실험**: EXP165 prefix 재사용 가능성·DP 회계·재적합 대조 검증 후 실행. 수동 cap·random cap·schema-only·RAG·full-doc·공통prefix no-late 등을 설계안에 따라 분리한다. 아직 private 실행 스크립트나 새 질의는 없다.

처음 제안한 최대12 후보/late 최대4는 전역 초기값이지 문헌 최적값이 아니다. 실제 branch 수·반복·K·최종 프로토콜은 공개 검증과 prefix 검토 후 고정한다. 원형 EXP165는 별도 reference로 남긴다.

## 3. 공개 입력에서 확인한 주의점

- Default: 공식 문서 X1~X23과 실제 컬럼명의 대응을 UCI variables.description으로 확인했다. PAY_0=X6(9월), PAY_2=X7(8월). 임의로 PAY_1을 만들지 않는다.
- Bank: bank-additional과 bank-full 설명이 섞이지 않게 기존 bank-names.txt의 변수 정의 블록만 검색에 사용한다. duration은 원래 입력에서 빠져 있으므로 출력 대상에 없다.
- ACS: 2018 **1-year** 공식 dictionary 사용. 현재 컬럼 전체+MIG 정의를 일괄 추출한다. same_address_1year=MIG==1 변환은 기존 준비 코드에서 확인했다. 실제 행은 읽지 않는다.
- Housing: sklearn 1.7.2 공식 설명을 revision 경로로 저장. clipping 범위는 연구자 고정 정책이지 실제 분포 극값이라고 설명하지 않는다.
- 원문에 있는 공개 성능/클래스 비율/분포 요약은 검색 텍스트에서 제외한다. 원문 snapshot에는 메타데이터 전체가 있을 수 있지만 허용된 변수 정의만 prompt로 전달한다.
- **현재 공식 변수 정의 묶음은 짧다.** top8 검색에서 전체 문서가 들어가면 RAG와 full-doc이 같은 근거 집합이 된다. 이 경우 검색의 기여를 입증했다고 주장할 수 없다. full-doc 대조를 필수로 두고, 외부 공개 문헌 확장은 별도 source audit 뒤에만 한다.
- 검색·token 사전 검증은 대형 LLM 가중치가 필요 없다. 공식 BGE ONNX(~2.27GB)와 Qwen tokenizer만 CPU로 준비한다. Qwen27B 가중치는 아직 다운로드하지 않는다.

## 4. DP 경계

공개 후보 생성은 보호 레코드 독립적이어야 한다. 실제 관계 분포는 LLM 수치가 아닌 DP 질의로만 측정한다. 향후 각 독립 출력 ε≤1, δ=1e-6, row add/remove; EXP165의 전체ρ 배정 PrivTree10%/main85.5%/late4.5% 유지. 같은 prefix의 분기 결과를 공동 공개하면 추가 분기 비용이 합성된다는 점을 별도로 회계한다. 새 private 질의 전 transcript·원측정·출처·fit 복원 가능성을 검증한다.

## 5. 작업 기록

| 시각(KST) | 작업 | 결과 |
|---|---|---|
| 2026-11-19 13:12~ | 기존 계획·기전·AGENTS·GPU 조회 | 모든 GPU 점유, 호스트 PID 소유 확인 불가. GPU 새 실행 없음 |
| 2026-11-19 | 공개 스키마·workload·공식 문서 수집 | 7개 구성. 자료형/고정 범위만 읽음; 실제 CSV 읽기 없음 |
| 2026-11-19 | 입력 준비 1차 | Housing References marker가 현재 local sklearn과 pinned 1.7.2에서 다름을 감지해 중단. pinned 원문의 rubric marker로 수정 |
| 2026-11-19 | 공개 검사 1차 | UCI variable_info CRLF가 저장/재독 시 정규화되어 char offset 불일치. 조각화 전 줄바꿈 정규화로 수정. 실패 산출물은 attempts/input_attempt1 보관 |
| 2026-11-19 13:20경 | 공개 검사 2차 | 19개 검사 모두 통과. 오류를 건너뛰고 downstream으로 진행하지 않음 |
| 2026-11-19 | 별도 CPU 환경·공식 BGE ONNX/Qwen tokenizer 준비 | 진행 상태는 status.json·진행현황 문서에서 자동 갱신 |
| 2026-11-19 | CPU 검색 1차 | 공식 ONNX가 token_embeddings/sentence_embedding 두 출력을 제공하는데 단일 출력 가정이 맞지 않아 중단. 실제 graph 계약을 확인하고 CLS와 공식 sentence pooling의 정규화 결과를 대조하도록 수정. 실패 log 보존 |
| 2026-11-19 | CPU 검색 2차 | 7개 통과(38.76초). 7개 모두 RAG/full-doc 근거 집합 동일. 본 LLM 호출은 0 |
| 2026-11-19 | 추가 입력 검수 | ACS MIG/WKHP 정의가 char 경계에서 분리된 부분 발견. 문단 우선 경계로 보완하고 모든 ACS 변수 정의 블록 보존 검사를 추가. 20개 검사 통과. 이전 입력·검색 결과는 attempts/input_attempt2_before_block_preservation에 보관 |
| 2026-11-19 | DP prefix 읽기 전용 검수 | EXP165 35회 저장 측정·순서·배열 모양·초기1way·main·late 비용·동결 Python 소스 확인 통과. 실제 fitted model 재구성·sampling 재현은 아직 검증 전. 이 감사의 DP 산출물은 LLM 입력에 전달하지 않음 |
| 2026-11-19 13:30 | 1–2단계 최종 검수 | 블록 경계 보완 후 CPU 7/7 통과(37.87초), 입력 1056–3402토큰. 20개 공개 검사·35개 prefix 감사 통과, 기존 참조 소스·결과표 해시 불변. phase2_completion.json·review.md 저장. GPU 모든 장치 점유/소유 확인 불가로 본 LLM·합성·평가 미시작 |

## 6. 검증 및 한계

- 테스트 결과: `tests/public_validation.json`(20개), 실패 기록 `attempts/input_attempt1/tests/public_validation.json`. 하이브리드 검사 `tests/hybrid_validation.json`, DP prefix 검사 `parent_audit/report.json`.
- 공개 입력 해시: `inputs_manifest.json`; 원문 출처·추출법 `source_manifest.json`; 허용 파일 읽기 `public_read_audit.json`.
- PublicReader는 이 준비 코드의 정확한 파일 allowlist다. OS sandbox 자체를 증명하는 것은 아니다. 실제 LLM 실행에는 준비된 공개 입력만 전달한다.
- prompt_preview는 실행 불가 미리보기다. 현재 2400자 단위 분할은 CPU bootstrap이며 제안했던 300~600 tokens 분할을 검증했다고 주장하지 않는다. 실제 tokenizer 길이와 decoder 검사를 통과한 최종 입력은 따로 고정한다.
- ONNX 의미 fixture는 기본 sanity 검사이며 PyTorch와 비트 단위 일치/LLM 후보 품질 증명이 아니다.
- 전체 7개는 이미 반복 사용한 개발 데이터셋이다. 이후 일반화 주장은 새로운 데이터셋 검증을 필요로 한다.

## 7. 다음 단계

- CPU 하이브리드 검색·토큰 길이 검증 완료 뒤 실제 결과와 소요시간 기록.
- GPU 사용 가능·소유를 확인한 뒤 공개 적재 검사. 확인 불가하면 대기하며 기존 프로세스는 그대로 둔다.
- 후보 의미 검토 및 final protocol 동결 전 private 합성·평가를 시작하지 않는다.

## 8. 재현

`python3 scripts/exp169_public_rag.py verify` / `python3 scripts/exp169_public_tests.py`.
CPU 검색은 별도 `.runtime/envs/rag_exp169`에서 `exp169_hybrid.py` 실행. 다운로드 revision, package lock, 파일 SHA, 검색 결과·prompt는 각 runtime/hybrid 아래 저장한다.
각 단계 명령이 전용 `김영석/진행현황/EXP169_공개문서_RAG_관계선택.md`를 갱신한다. 기존 통합/다른 실험 현황은 덮어쓰지 않는다.

## 9. 2026-11-19T19:07:41+09:00 · v2 근거 ID 재실험 등록

v1 공개14요청의10건 인용 불일치를 보완하기 위해, LLM이 원문을 재작성하지 않고 고정 evidence ID를 선택하며 프로그램이 exact source span을 복원하는 별도 v2를 등록했다. 29오류검사/17문법컴파일 및 CPU 모의 전체흐름 검증 통과. 모델·검색·관계선정·DP 조건은 유지. 이전 소스와 응답 보존, 14조건 전체 신규 실행. 자세한 계획/검증/시작·완료 KST/한계는 experiments/2026-11-19_EXP169_v2_근거ID_재실험.md와 results/exp169_public_rag_relations/evidence_ids_v2/에 기록한다.

### v2 공개 추출 완료 · 2026-11-19T19:22:55+09:00

14조건 전부 인용·구조 검증 통과(기존4/14→v2 14/14), 실제강화fixture4개/사후raw재검증14개 통과. 실제전체14.8분, GPU4 해제. 단, 일부 후보의 시간기준·필수조건 설명에 의미QA가 남아 있어 private후보 승인/DP 합성·평가는 아직 진행하지 않았다. 상세결과/원자료: results/exp169_public_rag_relations/evidence_ids_v2/completion_review.md 및completion_comparison.json.
