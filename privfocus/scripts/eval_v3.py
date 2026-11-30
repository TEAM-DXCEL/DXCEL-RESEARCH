"""Shared v3 evaluation entry point (EXP-022 Adult / Default Credit split only).

  python scripts/eval_v3.py --dataset adult --synthetic path/to/synthetic.csv --value-format decoded \
      --out results/my_eval [--generation-metadata run_metadata.json | --confirm-train-split]
  python scripts/eval_v3.py --manifest my_outputs.json --out results/my_eval
  python scripts/eval_v3.py ... --check-only          (pre-checks only, nothing written)

Pre-checks run first and stop the run before any long evaluation (eval_v3_checks.py). Evaluation rules come from the
frozen protocol; device settings are separate (DEVICES below). Guide: docs/평가_파이프라인_v3.md"""
import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v3_checks as K  # noqa: E402

MAX_WORKERS = 6

# ----------------------------------------------------------------------------------------------- device settings
# Kept apart from the evaluation rules: a device only decides where the frozen computations run. A new device entry
# must reproduce the CPU values of the reproduction manifest before it is marked supported.
DEVICES = {
    'cpu': dict(supported=True, env={'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                     'OPENBLAS_NUM_THREADS': '1'},
                note='기본 장치. 모든 worker에서 GPU를 숨기고 내부 thread 1개'),
    'cuda': dict(supported=False, note='GPU 실행은 이번 버전에서 지원하지 않습니다'),
}


@dataclass
class DeviceConfig:
    name: str
    workers: int
    threads: int = 1

    def apply(self):
        spec = DEVICES.get(self.name)
        if spec is None or not spec['supported']:
            known = ', '.join(f"{k}({'지원' if v['supported'] else '미지원'})" for k, v in DEVICES.items())
            raise SystemExit(
                f"[장치 오류] --device {self.name}: 이번 버전({'eval_v3 1.0'})은 CPU만 지원합니다. 알려진 장치: {known}.\n"
                '       평가 규칙(지표·표본·seed)은 장치와 무관하므로 --device cpu로 실행하면 같은 프로토콜 값이 나옵니다.\n'
                '       GPU 지원은 향후 버전에서 CPU 결과 재현 확인 후 추가됩니다(docs/평가_파이프라인_v3.md 9절).')
        if not 1 <= self.workers <= MAX_WORKERS:
            raise SystemExit(f'[설정 오류] --workers {self.workers}: 1–{MAX_WORKERS} 사이로 지정하세요.')
        for k, v in spec['env'].items():
            os.environ[k] = v
        return spec


# ----------------------------------------------------------------------------------------------- inputs

def safe_id(text):
    return re.sub(r'[^0-9A-Za-z가-힣._-]+', '_', str(text)).strip('_') or 'output'


def outputs_from_args(a, rep):
    if a.manifest:
        p = Path(a.manifest)
        if not p.is_file():
            rep.error(p, None, 'manifest 파일이 없습니다', '경로를 확인하세요.')
            return []
        try:
            man = json.loads(p.read_text())
        except ValueError as e:
            rep.error(p, None, f'JSON으로 읽을 수 없습니다: {e}', 'docs/평가_파이프라인_v3.md 4절 형식으로 작성하세요.')
            return []
        raw = man.get('outputs') if isinstance(man, dict) else None
        if not raw:
            rep.error(p, 'outputs', 'outputs 목록이 없거나 비어 있습니다', '{"outputs": [{...}, ...]} 형식으로 작성하세요.')
            return []
        items = []
        for n, o in enumerate(raw):
            where = f'{p} outputs[{n}]'
            ds = o.get('dataset') or man.get('dataset') or a.dataset
            if 'path' not in o:
                rep.error(where, 'path', 'path가 없습니다', '합성 CSV 경로(저장소 루트 기준 또는 절대 경로)를 넣으세요.')
                continue
            path = Path(o['path']) if Path(o['path']).is_absolute() else K.ROOT / o['path']
            label = o.get('label') or path.stem
            items.append(dict(dataset=ds, path=str(path), label=label, seed=o.get('seed'), group='eval_v3',
                              id=safe_id(o.get('id') or (f"{label}_seed{o['seed']}" if o.get('seed') is not None else label)),
                              value_format=o.get('value_format') or a.value_format,
                              generation_metadata=o.get('generation_metadata'),
                              confirmed=bool(o.get('train_split_confirmed', a.confirm_train_split)), where=where))
        return items
    if not a.synthetic:
        rep.error('명령줄', None, '--synthetic 또는 --manifest가 필요합니다', 'docs/평가_파이프라인_v3.md 2절의 예시를 보세요.')
        return []
    path = Path(a.synthetic).resolve()
    # default label: the last folders of the path (generators usually write <...>/seed<s>/synthetic.csv)
    label = a.label or ('/'.join(path.parent.parts[-3:]) if path.stem == 'synthetic' else path.stem)
    return [dict(dataset=a.dataset, path=str(path), label=label, seed=a.seed, group='eval_v3', id=safe_id(label),
                 value_format=a.value_format, generation_metadata=a.generation_metadata,
                 confirmed=a.confirm_train_split, where='명령줄')]


def precheck(a, device):
    rep = K.Report()
    items = outputs_from_args(a, rep)
    K.check_environment(rep)
    for ds in sorted({i['dataset'] for i in items if i['dataset'] in K.DATASETS}):
        K.check_split(ds, rep)
    ids = [i['id'] for i in items]
    for d in sorted({x for x in ids if ids.count(x) > 1}):
        rep.error(a.manifest or '명령줄', 'id', f"출력 id '{d}'가 중복됩니다(결과 폴더 충돌)", 'manifest에서 id 또는 label/seed를 다르게 지정하세요.')
    for it in items:
        if it['dataset'] not in K.DATASETS:
            rep.error(it['where'], 'dataset', f"지원하지 않는 데이터셋 '{it['dataset']}'",
                      f"--dataset 또는 manifest의 dataset을 {' / '.join(K.DATASETS)} 중 하나로 지정하세요(EXP-022 분할만 지원).")
            continue
        if it['value_format'] not in K.VALUE_FORMATS:
            rep.error(it['where'], 'value_format', '입력 형식이 선언되지 않았거나 지원하지 않는 형식입니다'
                      f" (받은 값: {it['value_format']})",
                      '복원된 실제 값(원래 범주 문자열, 실제 수치)인 CSV만 지원합니다. 맞으면 --value-format decoded '
                      '(manifest는 value_format: "decoded")로 선언하세요. 구간 번호 CSV는 먼저 복원하세요.')
        it['rows'] = K.check_csv(it['path'], it['dataset'], rep)
        it['train_split'] = K.train_status(it['dataset'], it['path'], it['generation_metadata'], it['confirmed'], rep)
        it['sha256'] = K.sha(it['path']) if Path(it['path']).is_file() else None
    if a.out:
        K.check_out(a.out, rep)
    elif not a.check_only:
        rep.error('명령줄', None, '--out이 없습니다', '결과를 저장할 새 폴더를 --out으로 지정하세요.')
    return rep, items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=K.DATASETS)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--synthetic', help='합성 CSV 하나')
    g.add_argument('--manifest', help='여러 출력의 JSON manifest')
    ap.add_argument('--value-format', help="입력 형식 선언. 이번 버전은 'decoded'(복원된 실제 값)만 지원")
    ap.add_argument('--label', help='표에 쓸 이름(CSV 하나일 때)')
    ap.add_argument('--seed', type=int, help='생성 seed(기록·표시용, CSV 하나일 때)')
    ap.add_argument('--generation-metadata', help='생성 실행 메타데이터 JSON(train_sha256 포함)')
    ap.add_argument('--confirm-train-split', action='store_true',
                    help='메타데이터가 없을 때: 등록 Train으로 생성했음을 확인(sha 불일치는 덮어쓰지 못함)')
    ap.add_argument('--out', help='결과 폴더(새 폴더)')
    ap.add_argument('--device', default='cpu', help='실행 장치(이번 버전은 cpu만 지원)')
    ap.add_argument('--workers', type=int, default=MAX_WORKERS, help=f'병렬 worker 수(1–{MAX_WORKERS})')
    ap.add_argument('--no-reference', action='store_true', help='실제 기준선 참고 열을 계산하지 않음')
    ap.add_argument('--check-only', action='store_true', help='사전 검사만 하고 종료')
    a = ap.parse_args()

    device = DeviceConfig(a.device, a.workers)
    device_spec = device.apply()          # before any heavy import (torch via POT)
    rep, items = precheck(a, device)
    print(rep.text() or '사전 검사: 오류 없음')
    for it in items:
        if it.get('rows') is not None and it['dataset'] in K.DATASETS:
            print(f"  {it['id']}: {it['rows']:,}행, 학습 분할 {it['train_split'].get('status')}")
    if rep.errors:
        raise SystemExit(f'사전 검사 오류 {len(rep.errors)}건: 평가를 시작하지 않았습니다(아무 파일도 쓰지 않음).')
    if a.check_only:
        print('사전 검사 통과(--check-only: 평가는 실행하지 않음)')
        return

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(out / '.eval_v3.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f'[출력 오류] {out}을 다른 eval_v3 실행이 쓰고 있습니다. 다른 --out을 지정하세요.')
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    import eval_v3_runner as V           # heavy imports after the device is configured
    import importlib.metadata as md
    import platform
    P = V.C.read(K.PROTOCOL_FILE)
    own = ['scripts/eval_v3.py', 'scripts/eval_v3_checks.py', 'scripts/eval_v3_runner.py', 'scripts/exp104_report.py',
           '진원규/EXP-103_v3_reevaluation/scripts/exp103_aggregate.py', 'scripts/exp022_common.py',
           'scripts/exp026_common.py', 'scripts/exp027_common.py']
    record = dict(
        version=V.VERSION, protocol=V.PROTOCOL_LABEL, protocol_sha256=K.PROTOCOL_SHA,
        protocol_changes_sha256=K.sha(K.PROTOCOL_CHANGES), rules=V.PIPELINE_RULES, command=sys.argv,
        started_utc=V.X.now(), device=dict(asdict(device), **{k: v for k, v in device_spec.items() if k != 'supported'}),
        python=sys.executable, python_version=platform.python_version(),
        packages={k: md.version(k) for k in list(K.ENVIRONMENT) + ['torch']},
        code_sha256=dict({p: K.sha(K.ROOT / p) for p in own}, **K.FROZEN_CODE),
        split={d: dict(id=K.REGISTRY[d]['split_id'], files=K.REGISTRY[d]['files'])
               for d in sorted({i['dataset'] for i in items})},
        seeds=dict(P['seeds'], c2st=P['exp103_freeze_clarifications']['c2st_seeds'], official_wsd=42, model=42,
                   common_n_rule=P['exp103_freeze_clarifications']['common_n_rule']),
        common_n=V.X.COMMON_N, common_n_draws=P['exp103_freeze_clarifications']['common_n_draws'],
        outputs=[{k: it[k] for k in ('id', 'label', 'dataset', 'seed', 'path', 'sha256', 'rows', 'value_format',
                                     'train_split')} for it in items],
        precheck=dict(warnings=rep.warnings, notes=rep.notes))
    V.C.save(out / 'run_record.json', record)
    status = V.run(out, items, device.workers, reference=not a.no_reference)
    V.summarize(out, items)
    record.update(finished_utc=V.X.now(), jobs=status['jobs'])
    V.C.save(out / 'run_record.json', record)
    (out / '.eval_v3.lock').unlink()
    print(f'완료: {out}/summary.md')


if __name__ == '__main__':
    main()
