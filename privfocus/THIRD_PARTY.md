# 외부 구현과 모델

- AIM / Private-PGM: `third_party/aim-reference-exp022/`. 원본 LICENSE·CITATION·pyproject를 함께 보존했습니다. 로컬 동결 소스의 바이트 해시는 publication_manifest에 있습니다.
- Python 라이브러리는 해당 환경의 배포 패키지로 설치하며 설치된 바이너리를 저장소에 복사하지 않습니다. OSQP 등 외부 의존성은 environments에 버전을 기록합니다.
- Qwen/Qwen3.5-27B-FP8 및 BAAI/bge-m3 모델 파일은 배포하지 않습니다. 공개 모델 식별자와 당시 revision은 `results/exp169_public_rag_relations/runtime/model_revisions.json`을 참조합니다. 모델 사용에는 각 모델 제공자의 라이선스를 확인해야 합니다.
- 공개 데이터·문서는 기존 기록의 출처를 유지하며 원본 학습/평가 행은 이 묶음에서 배포하지 않습니다.
