"""EXP-149 supervisor (CPU 48-59, 3 workers x 4 cores). One DP run = release (dpmm env) then generate (aim env), giving
PT_UNIF and PT_MID; each output is evaluated in its own process (privpgd env) as soon as its run passed (generation first).
Refuses without authorization_private.json; never retries a private start; a failed run stops new runs (passed outputs are
still evaluated); then the pre-registered summary.

  run        campaign (background)        public     public-fixture release+generation on the 7 real schemas
  self-test  refusal + queue logic, no process launched
"""
import os
import subprocess
import sys
import time
import exp149_common as C

LOOP = 20


def gen_status(ds, rep):
    p = C.run_dir(ds, 'PT_UNIF', rep) / 'run_metadata.json'
    if p.exists(): return C.read(p)['status']
    return 'failed' if (C.release_dir(ds, rep) / 'release_failed.json').exists() else 'pending'


def eval_done(ds, arm, rep):
    p = C.eval_dir(ds, arm, rep) / 'completion.json'
    return p.exists() and C.read(p).get('passed', False)


def progress(s):
    s['updated_kst'] = C.now(); C.save(C.STATE, s)
    js = s['jobs']; g = sum(j['generation'] == 'passed' for j in js); e = sum(j[a] == 'passed' for j in js for a in C.ARMS)
    lines = ['# EXP-149 · AIM + PrivTree baseline (7개 데이터셋, CPU)', '', f"갱신: {C.now()} · {s['stage']}",
             f'생성 {g}/{len(js)} · 평가 {e}/{2 * len(js)} (PT_UNIF·PT_MID) · CPU {C.CORES[0]}–{C.CORES[-1]}, 최대 {C.WORKERS}개 병행 · GPU 0', '',
             'private 자동 재시도·좋은 반복 선별·결과표 수정 없음.', '', '| 데이터셋 | 반복 | 생성 | 평가 UNIF | 평가 MID |', '|---|---:|---|---|---|']
    lines += [f"| {j['dataset']} | {j['rep']} | {j['generation']} | {j['PT_UNIF']} | {j['PT_MID']} |" for j in js]
    lines += ['', f'[실험 기록]({C.DOC}) · [프로토콜]({C.PROTOCOL}) · [상태]({C.STATE})', '']
    C.atomic_text(C.PROGRESS, '\n'.join(lines))


def launch(cmd, log, slot, py, evaluate=False):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x') as f:
        return subprocess.Popen(['nice', '-n', '10', 'taskset', '-c', ','.join(map(str, C.cores(slot))), str(py), *cmd],
                                cwd=C.ROOT, env=C.env(slot, evaluate), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def run_pair(ds, rep, slot, public=False, out=None):
    """Release then generation in one slot (blocking; used by the job wrapper and the public check)."""
    tag = f"{ds}_rep{rep}{'_public' if public else ''}"
    extra = ['--public', '--out', str(out / 'release')] if public else []
    p = launch([str(C.ROOT / 'scripts/exp149_release.py'), '--dataset', ds, '--rep', str(rep), *extra], C.RESULT / 'logs' / f'release_{tag}.log', slot, C.DPMM_PY)
    if p.wait() != 0: return False
    extra = ['--public', '--out', str(out / 'runs'), '--release', str(out / 'release')] if public else []
    p = launch([str(C.ROOT / 'scripts/exp149_generate.py'), '--dataset', ds, '--rep', str(rep), *extra], C.RESULT / 'logs' / f'generate_{tag}.log', slot, C.AIM_PY)
    return p.wait() == 0


def next_task(s, stop):
    if not stop:
        for j in s['jobs']:
            if j['generation'] == 'pending': return 'generation', j
    for j in s['jobs']:
        for arm in C.ARMS:
            if j['generation'] == 'passed' and j[arm] == 'pending': return arm, j
    return None


def schedule(s):
    import threading
    active, stop = [], False
    while True:
        for v in list(active):
            if v['alive']() : continue
            j, kind = v['job'], v['kind']; active.remove(v)
            if kind == 'generation':
                j['generation'] = 'passed' if gen_status(j['dataset'], j['rep']) == 'passed' else 'failed'; stop |= j['generation'] == 'failed'
            else: j[kind] = 'passed' if eval_done(j['dataset'], kind, j['rep']) else 'failed'
        task = next_task(s, stop)
        if task and len(active) < C.WORKERS:
            kind, j = task; slot = next(i for i in range(C.WORKERS) if all(v['slot'] != i for v in active))
            if kind == 'generation':
                assert not (C.release_dir(j['dataset'], j['rep']) / 'private_started.json').exists(), 'never retry a private start'
                th = threading.Thread(target=run_pair, args=(j['dataset'], j['rep'], slot), daemon=True); th.start(); alive = th.is_alive
            else:
                p = launch([str(C.ROOT / 'scripts/exp149_evaluate.py'), '--dataset', j['dataset'], '--rep', str(j['rep']), '--arm', kind],
                           C.RESULT / 'logs' / f"evaluate_{kind}_{j['dataset']}_rep{j['rep']}.log", slot, C.EVAL_PY, True)
                alive = lambda p=p: p.poll() is None
            j[kind] = 'running'; active.append(dict(alive=alive, job=j, slot=slot, kind=kind))
            s['stage'] = '생성 실패 · 새 생성 중단 · 통과 출력 평가' if stop else 'CPU 생성·평가'; progress(s); time.sleep(3); continue
        if not active and not task:
            return not stop and all(j['generation'] == 'passed' and all(j[a] == 'passed' for a in C.ARMS) for j in s['jobs'])
        progress(s); time.sleep(LOOP)


def initial_jobs():
    return [dict(dataset=ds, rep=r, generation=gen_status(ds, r) if gen_status(ds, r) in ('passed', 'pending') else 'failed',
                 **{a: 'passed' if eval_done(ds, a, r) else 'pending' for a in C.ARMS}) for ds, r in C.jobs()]


def run():
    assert C.AUTH.exists() and C.read(C.AUTH).get('approved') is True, 'No explicit user approval recorded for private runs'
    C.verify(); C.verify(evaluation=True)
    s = dict(stage='시작', started_kst=C.now(), pid=os.getpid(), jobs=initial_jobs())
    if any(j['generation'] == 'failed' for j in s['jobs']):
        s['stage'] = '중단: 이전 실패 기록 있음 (자동 재시도 없음)'; progress(s); return
    ok = schedule(s); s['generation_evaluation_finished_kst'] = C.now()
    if ok:
        s['stage'] = '요약 계산'; progress(s)
        with (C.RESULT / 'logs/summary.log').open('x') as f:
            ok = subprocess.run([str(C.EVAL_PY), str(C.ROOT / 'scripts/exp149_summary.py'), '--out', str(C.RESULT / 'summary')],
                                cwd=C.ROOT, env=C.env(0, True), stdout=f, stderr=subprocess.STDOUT).returncode == 0
    s['stage'] = '생성·평가·요약 완료' if ok else '생성·평가 또는 요약 실패 있음'; s['finished_kst'] = C.now(); progress(s)


def public():
    rows = []
    for ds in C.DATASETS:
        out = C.RESULT / 'tests/public_generation' / ds
        assert run_pair(ds, 0, 0, public=True, out=out), ds
        u, m = C.run_dir(ds, 'PT_UNIF', 0, out / 'runs'), C.run_dir(ds, 'PT_MID', 0, out / 'runs')
        mu, mm, acc = C.read(u / 'run_metadata.json'), C.read(m / 'run_metadata.json'), C.read(u / 'accounting.json')
        assert mu['status'] == mm['status'] == 'passed' and acc['epsilon_upper_bound'] <= 1 + 1e-9
        assert abs(acc['rho_used'] - acc['rho_total_target']) < 1e-9 * acc['rho_total_target']
        rows.append(dict(dataset=ds, epsilon=acc['epsilon_upper_bound'], rho_tree=acc['rho_tree'], rho_aim=acc['rho_aim'], bins=mu['bins'],
                         rows=C.read(u / 'integrity.json')['rows'], seconds=mu['elapsed_seconds']))
    C.save(C.RESULT / 'tests/public_generation.json', dict(passed=True, fixtures=rows, private_queries=0, finished_kst=C.now())); print(rows, flush=True)


def self_test():
    assert not C.AUTH.exists()
    try: run()
    except AssertionError as e: refused = 'approval' in str(e)
    else: refused = False
    assert refused and not C.STATE.exists()
    js = initial_jobs(); assert len(js) == 35 and all(j['generation'] == 'pending' for j in js)
    s = dict(jobs=[dict(j) for j in js]); assert next_task(s, False) == ('generation', s['jobs'][0])
    s['jobs'][0].update(generation='passed'); s['jobs'][1].update(generation='failed')
    assert next_task(s, True) == ('PT_UNIF', s['jobs'][0]); s['jobs'][0].update(PT_UNIF='passed'); assert next_task(s, True) == ('PT_MID', s['jobs'][0])
    C.save(C.RESULT / 'tests/supervisor.json', dict(passed=True, refuses_without_authorization=True, jobs=len(js), outputs=70, launched=0, finished_kst=C.now()))


if __name__ == '__main__':
    {'run': run, 'public': public, 'self-test': self_test}[sys.argv[1]]()
