"""EXP-164 supervisor: the EXP-149 scheduler (release then generation per DP run, evaluation as soon as a run passed, no
private retry, a failed run stops new runs) with EXP-164 paths/cores and entry points, then the pre-registered summary.

  run        campaign (background): refuses without authorization_private.json
  public     public-fixture release + generation on the 7 real schemas -> tests/public_generation.json
  self-test  refusal without authorization + queue logic -> tests/supervisor.json (no process launched)
"""
import os
import subprocess
import sys
import exp164_common as K

C = K.patch()
import exp149_supervise as S  # noqa: E402

_launch, _progress = S.launch, S.progress
ENTRY = str(C.ROOT / 'scripts/exp164_entry.py')
STEP = {'exp149_release.py': 'release', 'exp149_generate.py': 'generate', 'exp149_evaluate.py': 'evaluate'}


def launch(cmd, log, slot, py, evaluate=False):
    return _launch([ENTRY, STEP[os.path.basename(cmd[0])], *cmd[1:]], log, slot, py, evaluate)


def progress(s):
    _progress(s)
    text = C.PROGRESS.read_text().split('\n'); text[0] = '# EXP-164 · PrivTree 구간화 + COVERAGE_DEFER·LATE·혼합 해상도 (7개 데이터셋, CPU)'
    C.atomic_text(C.PROGRESS, '\n'.join(text))


S.launch, S.progress = launch, progress


def public_check():
    rows = {ds: K.check_run(C.run_dir(ds, 'PT_UNIF', 0, C.RESULT / 'tests/public_generation' / ds / 'runs')) for ds in C.DATASETS}
    v = C.read(C.RESULT / 'tests/public_generation.json')
    v.update(mixed_resolution={ds: {k: r[k] for k in ('passed', 'measurements', 'aggregated')} for ds, r in rows.items()},
             passed=bool(v['passed'] and all(r['passed'] for r in rows.values())))
    C.save(C.RESULT / 'tests/public_generation.json', v); print(v['mixed_resolution'], flush=True); assert v['passed']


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
            ok = subprocess.run([str(C.EVAL_PY), str(C.ROOT / 'scripts/exp164_summary.py')], cwd=C.ROOT, env=C.env(0, True),
                                stdout=f, stderr=subprocess.STDOUT).returncode == 0
    s['stage'] = '생성·평가·요약 완료' if ok else '생성·평가 또는 요약 실패 있음'; s['finished_kst'] = C.now(); progress(s)


def public():
    rows = []
    for ds in C.DATASETS:
        out = C.RESULT / 'tests/public_generation' / ds
        assert S.run_pair(ds, 0, 0, public=True, out=out), ds
        u, m = C.run_dir(ds, 'PT_UNIF', 0, out / 'runs'), C.run_dir(ds, 'PT_MID', 0, out / 'runs')
        mu, mm, acc = C.read(u / 'run_metadata.json'), C.read(m / 'run_metadata.json'), C.read(u / 'accounting.json')
        assert mu['status'] == mm['status'] == 'passed' and acc['epsilon_upper_bound'] <= 1 + 1e-9
        assert abs(acc['rho_used'] + acc['rho_unspent_reserve'] - acc['rho_total_target']) < 1e-9 * acc['rho_total_target']
        assert abs(acc['rho_tree'] - .1 * acc['rho_total_target']) < 1e-9 * acc['rho_total_target']
        rows.append(dict(dataset=ds, epsilon=acc['epsilon_upper_bound'], rho_tree=acc['rho_tree'], rho_aim=acc['rho_aim'], bins=mu['bins'],
                         late=len(acc['audit']['late_pairs']), rounds=mu['aim_rounds'], rows=C.read(u / 'integrity.json')['rows'], seconds=mu['elapsed_seconds']))
    C.save(C.RESULT / 'tests/public_generation.json', dict(passed=True, fixtures=rows, private_queries=0, finished_kst=C.now())); print(rows, flush=True)
    public_check()


if __name__ == '__main__':
    S.run = run
    {'run': run, 'public': public, 'self-test': S.self_test}[sys.argv[1]]()
