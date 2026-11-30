# PrivFocus — 개인정보 보호 합성 표 데이터 생성

**최종 발표 모델: EXP175 `F_RAG` / 주 복원 방식: `PT_UNIF`.**

실험 번호를 몰라도 읽을 수 있는 최종 모델 코드·설정·결과 묶음입니다. 기존 동결 코드는 수정하지 않고 원래 경로 구조로 보존했습니다. `F_NOLATE`는 LATE의 효과를 확인하기 위한 비교 조건이며 최종 모델과 구분합니다.

## 무엇을 하는 모델인가?

실제 표형 데이터의 정보를 DP 예산 안에서 측정한 뒤 새 합성 표본을 생성합니다.

1. **수치 표현**: 공개 후보 0·−1 등을 DP 빈도로 선별하고 전용 칸을 둡니다. 전체 학습 행에 PrivTree를 적용해 일반 수치 구간을 만듭니다.
2. **관계 측정**: 기본 표현을 유지하면서 수치 구간 열 쌍의 32·16·8 해상도 후보 중 AIM이 관계와 해상도를 함께 선택합니다.
3. **문서 관계 보완**: 공개 문서에서 LLM·RAG로 미리 추출·검증한 관계 후보 중 AIM이 아직 측정하지 않았고 모델 크기 제한을 만족하는 쌍만 LATE에서 측정합니다.
4. **생성·확인**: 모든 잡음 있는 통계로 Private-PGM을 적합해 표본을 생성하고 원래 값으로 복원합니다. 예측 활용도·분포 유사도·공격 진단을 평가합니다.

LLM은 실제 행이나 비공개 통계를 읽지 않습니다. 관계를 통계적으로 중요하다고 확정하지 않으며, 문서상 근거가 있는 후보를 제안합니다. EXP175가 끝난 후 LLM을 호출하는 방식이 아닙니다.

## 어디부터 읽으면 되나?

| 목적 | 자료 |
|---|---|
| 전체 설계·입력·출력 | [상세설계서 Word](results/exp175_full_nocov_late/toc_fix_20261130/PrivFocus_상세설계서_v0.3_목차수정.docx) · [PDF](results/exp175_full_nocov_late/toc_fix_20261130/PrivFocus_상세설계서_v0.3_목차수정.pdf) |
| 실험 번호와 실제 역할 | [코드·실험 안내](CODE_GUIDE.md) |
| 실행·재현 범위 | [재현 안내](REPRODUCIBILITY.md) |
| 원래 최종 실험 기록 | [EXP175 상세 기록](experiments/EXP-175_full_nocov_late.md) |
| 주·비교 조건 설정 | [F_RAG](results/exp175_full_nocov_late/F_RAG/protocol.json) · [F_NOLATE](results/exp175_full_nocov_late/F_NOLATE/protocol.json) |
| 7개 데이터셋 결과·판정 | [집계 보고서](results/exp175_full_nocov_late/summary/report.md) · [반복별 CSV](results/exp175_full_nocov_late/summary/per_run.csv) |
| baseline 비교 그림 | [4페이지 PDF](results/exp175_full_nocov_late/visualization_privfocus_20261123/PrivFocus_EXP175_baseline_comparison.pdf) |
| 공개 문서 관계 후보 | [수동 후보와 LLM 후보 비교](results/exp169_public_rag_relations/evidence_ids_v2/manual_vs_llm_rag_pairs.md) |
| 파일 출처·동결 소스 검증 | [공개 묶음 manifest](publication_manifest.json) |

## 설정과 검증 범위

- 출력별 ε≤1, δ=10⁻⁶, 행 단위 add/remove 인접성.
- 총 **ρ** 배분: 특수값 선택 1%, PrivTree 9%, AIM 본선택·측정 85.5%, LATE 예약 4.5%. ε의 단순 분할이 아닙니다.
- COVERAGE=0, DEFER=off, `max_model_size=80`, `max_iters=1000`, 해상도 32/16/8, 수치쌍 LATE 해상도 16.
- 두 조건 × 7개 데이터셋 × 5회 = 생성 70회, 복원본 평가 140건. 최종 F_RAG 주 복원 결과는 35건입니다.
- RAG 후보 47쌍: Adult 0, Default Credit 12, Bank 5, Shoppers 5, MAGIC 8, ACS Mobility CA 12, Housing 5.
- 주 결과는 PT_UNIF, PT_MID는 같은 이산 합성 표본의 참고 복원입니다.

여러 반복·조건의 출력을 함께 사용하면 DP 비용이 합성됩니다. 이 저장소 전체가 공동 ε=1이라는 뜻은 아닙니다. 평가 수치는 원본 평가 데이터를 사용하는 **비DP 연구 진단**이며 생성기의 DP 보장 범위와 구분합니다.

## 현재 근거의 한계

같은 7개 개발 데이터셋을 반복 사용했습니다. 모든 데이터·지표의 개선, 새 데이터셋 일반화, 보편적 SOTA를 확정하지 않습니다. LATE의 일관된 성능 우위와 RAG 검색 자체의 고유한 이득도 아직 입증되지 않았습니다. 공개 근거 관계 후보의 자동화와 누락 보완 구조로 설명합니다.

## 포함·제외

생성·평가 코드와 필요한 이전 구현, 동결 manifest·프로토콜, 공개 문서·프롬프트·검증된 LLM 출력, 실행 회계·메타데이터, 집계, 상세설계서와 시각화를 포함합니다. 대형 합성 CSV·이산 표본·잡음 있는 측정 배열은 GitHub **`privfocus-exp175-20261130` 릴리스**의 아카이브에 별도로 제공합니다.

원본 Train/Holdout/Test 행, 비밀 난수 seed/state, 인증정보, 설치된 가상환경·모델 가중치, 평가기의 작업용 캐시는 포함하지 않습니다. 과거 서버의 절대 경로·CPU 배치는 역사 기록에 그대로 남겨 둡니다.
