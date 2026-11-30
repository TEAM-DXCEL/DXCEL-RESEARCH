"""EXP-165 supervisor: the EXP-164 supervisor (EXP-149 scheduler) with EXP-165 paths and entry points, then the summary.
  run | public | self-test
"""
import os
import subprocess
import sys
import exp165_common as K

C = K.patch()
import exp164_supervise as S164  # noqa: E402
import exp164_common as K164  # noqa: E402

S = S164.S
S164.ENTRY = str(C.ROOT / 'scripts/exp165_entry.py')
_progress = S.progress


def progress(s):
    _progress(s)
    text = C.PROGRESS.read_text().split('\n'); text[0] = '# EXP-165 · PrivTree + 관계 측정, 쌍 해상도를 AIM 선택으로 (7개 데이터셋, CPU)'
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
            ok = subprocess.run([str(C.EVAL_PY), str(C.ROOT / 'scripts/exp165_summary.py')], cwd=C.ROOT, env=C.env(0, True),
                                stdout=f, stderr=subprocess.STDOUT).returncode == 0
    s['stage'] = '생성·평가·요약 완료' if ok else '생성·평가 또는 요약 실패 있음'; s['finished_kst'] = C.now(); progress(s)


def public():
    S164.public()
    v = C.read(C.RESULT / 'tests/public_generation.json')
    v['levels'] = {ds: K.check_run(C.run_dir(ds, 'PT_UNIF', 0, C.RESULT / 'tests/public_generation' / ds / 'runs'))['levels'] for ds in C.DATASETS}
    C.save(C.RESULT / 'tests/public_generation.json', v); print(v['levels'], flush=True)


if __name__ == '__main__':
    S.run = run
    {'run': run, 'public': public, 'self-test': S.self_test}[sys.argv[1]]()
