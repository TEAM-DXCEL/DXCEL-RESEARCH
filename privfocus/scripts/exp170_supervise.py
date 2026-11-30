"""EXP-170 supervisor: the EXP-168 supervisor (EXP-164 / EXP-149 scheduler) with EXP-170 paths and entry points, then the summary.
  run | public | self-test
"""
import os
import subprocess
import sys
import exp170_common as K

C = K.patch()
import exp168_supervise as S168  # noqa: E402  (sets S164.ENTRY to exp168_entry and wraps progress; both replaced below)

S164, S = S168.S164, S168.S
S164.ENTRY = str(C.ROOT / 'scripts/exp170_entry.py')
_progress = S168._progress


def progress(s):
    _progress(s)
    text = C.PROGRESS.read_text().split('\n'); text[0] = '# EXP-170 · PrivTree(전체 행) + 특수값 칸 분리 + PTRES 관계 측정 (7개 데이터셋, CPU)'
    C.atomic_text(C.PROGRESS, '\n'.join(text))


S.progress = progress


def run():
    assert C.AUTH.exists() and C.read(C.AUTH).get('approved') is True, 'No explicit user approval recorded for private runs'
    C.verify(); C.verify(evaluation=True)
    s = dict(stage='시작', started_kst=C.now(), pid=os.getpid(), jobs=S.initial_jobs())
    if any(j['generation'] == 'failed' for j in s['jobs']):
        s['stage'] = '중단: 이전 실패 기록 있음 (자동 재시도 없음)'; progress(s); return
    ok = S.schedule(s); s['generation_evaluation_finished_kst'] = C.now()
    ok = ok and all(K.check_run(C.run_dir(j['dataset'], 'PT_UNIF', j['rep']))['passed'] for j in s['jobs'])
    if ok:
        s['stage'] = '요약 계산'; progress(s)
        with (C.RESULT / 'logs/summary.log').open('x') as f:
            ok = subprocess.run([str(C.EVAL_PY), str(C.ROOT / 'scripts/exp170_summary.py')], cwd=C.ROOT, env=C.env(0, True),
                                stdout=f, stderr=subprocess.STDOUT).returncode == 0
    s['stage'] = '생성·평가·요약 완료' if ok else '생성·평가 또는 요약 실패 있음'; s['finished_kst'] = C.now(); progress(s)


def public():
    S168.public()
    v = C.read(C.RESULT / 'tests/public_generation.json')
    for ds in C.DATASETS:
        rel = C.read(C.RESULT / 'tests/public_generation' / ds / 'release' / 'release.json')
        assert rel['experiment'] == 'EXP-170' and rel['code'].startswith('exp170_atoms')
        v['special_cells'][ds].update(tree_bins={c: r['tree_bins'] for c, r in rel['columns'].items()},
                                      merged={c: r['code_only_bins_merged'] for c, r in rel['columns'].items() if r['code_only_bins_merged']})
    C.save(C.RESULT / 'tests/public_generation.json', v); print({ds: x.get('merged') for ds, x in v['special_cells'].items()}, flush=True)


if __name__ == '__main__':
    S.run = run
    {'run': run, 'public': public, 'self-test': S.self_test}[sys.argv[1]]()
