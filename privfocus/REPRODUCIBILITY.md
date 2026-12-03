# 재현 안내와 범위

## 1. 설치 없이 결과·회계 확인

```bash
python privfocus/verify_bundle.py
```

표준 라이브러리만 사용합니다. 배포 manifest 해시, 동결 소스, 두 조건의 70개 생성 회계와 140개 평가 완료 기록, 47쌍 목록을 확인합니다. 원본 행을 읽거나 새 비공개 질의를 하지 않습니다.

## 2. 공개 fixture로 생성 코드 확인

Python 및 패키지의 실제 설치 버전은 `environments/`에 기록했습니다. `aim.json`이 생성 환경입니다. 해당 버전의 의존성과 `third_party/aim-reference-exp022`의 pyproject를 참조해 분리된 환경을 준비합니다. 패키지 버전 목록은 당시 환경 기록이며 모든 플랫폼의 설치 성공을 보장하는 lock 파일은 아닙니다.

```bash
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu \
  python privfocus/public_demo.py --dataset adult --condition F_RAG --out /tmp/privfocus-public-demo
```

공개 스키마로 만든 가상 행과 이미 생성한 **공개 fixture 전용** PrivTree release를 사용합니다. 64행·적합 반복 2·축소 라운드의 코드 동작 점검이며 원래 성능 실험이 아닙니다. `public_demo.py`는 공개 데이터 경로와 현재 CPU affinity만 이 프로세스에서 조정하고, 동결 생성 소스·DP 메커니즘은 바꾸지 않습니다. 이 명령으로 원본 행에 대한 DP 학습을 시작하지 않습니다.

## 3. 과거 실험의 정확한 감사 재현

- `results/exp175_full_nocov_late/freeze_record.json`: 원 실험의 입력·소스·release 해시.
- `publication_manifest.json`: 포함 파일의 원본 해시와 제외 이유.
- `results/exp175_full_nocov_late/<조건>/runs/...`: 최종 모델과 LATE 제거 비교 조건의 회계·측정 메타데이터·출력 무결성.
- GitHub 릴리스 아카이브: 합성 CSV·이산 합성 표본·잡음 있는 측정 배열. 아카이브 경로 기준은 `privfocus/`입니다.

원본 Train/Holdout/Test, 모델 가중치, 가상환경 바이너리는 제공하지 않습니다. 비밀 DP 난수는 원래도 저장하지 않았으므로 재학습 결과를 바이트 단위로 동일하게 만들 수 없습니다.

## 4. 신규 데이터의 전체 학습

원 실험의 실행 진입점은 아래와 같지만, **현재 서버 전용 경로·CPU 배치·승인·해시 검증을 갖는 역사 코드**입니다. 다른 컴퓨터에서 그대로 실행되는 단일 명령 패키지라고 주장하지 않습니다.

```text
exp175_entry.py generate --condition F_RAG --dataset <dataset> --rep <0..4>
exp175_entry.py evaluate --condition F_RAG --dataset <dataset> --rep <0..4> --arm PT_UNIF
```

신규 실행에는 데이터 수집·정제·분할, 공개 스키마와 범위·도메인·워크로드 확정, 새로운 DP 특수값 선택·PrivTree release, 경로·환경·자원 설정, 공개 시험·소스 동결·승인 기록이 필요합니다. 과거 freeze나 authorization 기록을 새 실행의 승인으로 재사용하지 않아야 합니다. 원본을 바꾸지 않고 별도 실행 구성과 새 동결·회계를 만드는 것이 필요합니다.

## 5. 평가 수치의 해석

Utility 공통 N, Fidelity, Privacy 공개본/공통 N은 구분합니다. 연구용 평가 집계는 원본 데이터를 사용하며 그 공개가 생성기 DP 보장에 자동 포함되는 것은 아닙니다. 같은 7개 개발 데이터셋에서의 결과이므로 새 산업 데이터 검증을 대신하지 않습니다.
