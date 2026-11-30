"""EXP-175 supervisor: 70 private generations (aim env) + 140 evaluations (privpgd env) on CPU 32-63, then the summary.

Scheduling: WORKERS slots of 4 cores. A slot runs one job at a time: generation (condition, dataset, rep), or one
evaluation (PT_UNIF / PT_MID) of a generated run. Evaluations of finished runs go first. The Housing rep0 pilot
(both conditions) must pass before any other private generation starts. On any generation failure no new private
generation starts (running ones finish; no retry). Status: supervisor_status.json and progress.md (atomic writes).
  run | self-test (job list and paths only)
"""
import os
import subprocess
import sys
import time
import exp175_common as K

C = K.patch('F_RAG')   # env() / cores() only


def gen_state(j):
    rd = K.run_dir(j['condition'], j['dataset'], 'PT_UNIF', j['rep'])
    if (rd / 'ablation_check.json').exists() and K.read(rd / 'ablation_check.json')['passed']: return 'passed'
    return 'failed' if (rd / 'private_started.json').exists() else 'pending'


def eval_state(j, arm):
    p = K.eval_dir(j['condition'], j['dataset'], arm, j['rep']) / 'completion.json'
    if p.exists(): return 'passed' if K.read(p).get('passed') else 'failed'
    return 'failed' if p.parent.exists() else 'pending'


def launch(cmd, log, slot, py, evaluate):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x') as f:
        return subprocess.Popen(['nice', '-n', '10', 'taskset', '-c', ','.join(map(str, C.cores(slot))), str(py), str(K.ROOT / 'scripts/exp175_entry.py'), *cmd],
                                cwd=K.ROOT, env=C.env(slot, evaluate), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def progress(s):
    jobs = s['jobs']; g = sum(j['generation'] == 'passed' for j in jobs); e = sum(j[a] == 'passed' for j in jobs for a in K.ARMS)
    gf = sum(j['generation'] == 'failed' for j in jobs); ef = sum(j[a] == 'failed' for j in jobs for a in K.ARMS)
    s.update(updated_kst=K.now(), generation_passed=g, evaluation_passed=e, generation_failed=gf, evaluation_failed=ef)
    K.save(K.STATE, s)
    rows = ['|슬롯|PID|단계|작업|', '|---|---:|---|---|'] + [f"|{v['slot']}|{v['pid']}|{v['kind']}|{v['name']}|" for v in s.get('active', [])]
    K.atomic_text(K.PROGRESS, '\n'.join([
        '# EXP-175 · FULL + COVERAGE·DEFER 제거 + LATE(RAG) / LATE 없음 (7개 데이터셋, CPU)', '',
        f"갱신 {s['updated_kst']} KST · 상태: {s['stage']}", '',
        f'생성 {g}/70 통과 (실패 {gf}) · 평가 {e}/140 통과 (실패 {ef}). CPU {K.CORES[0]}–{K.CORES[-1]}, {K.WORKERS}작업 × 4코어, GPU 미사용.',
        '자동 재시도 없음. 출력마다 (1, 1e-6)-DP, 여러 출력 공동 공개는 합성 회계 필요.', ''] + rows) + '\n')


def schedule(s):
    active, slots = [], list(range(K.WORKERS)); stop = False
    pilot = [j for j in s['jobs'] if (j['dataset'], j['rep']) == ('california_housing', 0)]
    while True:
        for v in list(active):
            rc = v['proc'].poll()
            if rc is None: continue
            active.remove(v); slots.append(v['slot']); j = v['job']
            if v['kind'] == 'generate':
                j['generation'] = gen_state(j) if rc == 0 else 'failed'
                if j['generation'] != 'passed': stop = True
            else:
                j[v['arm']] = eval_state(j, v['arm']) if rc == 0 else 'failed'
        pilot_ok = all(j['generation'] == 'passed' for j in pilot)
        while slots:
            ev = next(((j, a) for j in s['jobs'] if j['generation'] == 'passed' for a in K.ARMS
                       if j[a] == 'pending' and not any(v['job'] is j and v.get('arm') == a for v in active)), None)
            gen = None if stop else next((j for j in s['jobs'] if j['generation'] == 'pending' and not any(v['job'] is j for v in active)
                                          and (pilot_ok or j in pilot)), None)
            slot = slots[0]
            if ev:
                j, a = ev; name = f"{j['condition']}_{j['dataset']}_{a}_rep{j['rep']}"
                p = launch(['evaluate', '--condition', j['condition'], '--dataset', j['dataset'], '--rep', str(j['rep']), '--arm', a],
                           K.RESULT / 'logs' / f'evaluate_{name}.log', slot, K.EVAL_PY, True)
                active.append(dict(proc=p, slot=slot, job=j, kind='evaluate', arm=a, name=name)); j[a] = 'running'
            elif gen:
                j = gen; name = f"{j['condition']}_{j['dataset']}_rep{j['rep']}"
                p = launch(['generate', '--condition', j['condition'], '--dataset', j['dataset'], '--rep', str(j['rep'])],
                           K.RESULT / 'logs' / f'generate_{name}.log', slot, K.AIM_PY, False)
                active.append(dict(proc=p, slot=slot, job=j, kind='generate', name=name)); j['generation'] = 'running'
            else: break
            slots.pop(0)
        s['active'] = [dict(slot=v['slot'], pid=v['proc'].pid, kind=v['kind'], name=v['name']) for v in active]
        s['stage'] = ('중단: 생성 실패 (새 비공개 시작 없음, 실행 중 작업만 마무리)' if stop else
                      '파일럿(Housing rep0) 실행' if not pilot_ok else '생성·평가 실행')
        progress(s)
        if not active: break
        time.sleep(30)
    return all(j['generation'] == 'passed' and all(j[a] == 'passed' for a in K.ARMS) for j in s['jobs'])


def run():
    assert K.AUTH.exists() and K.read(K.AUTH).get('approved') is True, 'No explicit user approval recorded for private runs'
    for c in (None,) + K.CONDITIONS: K.verify(False, c); K.verify(True, c)
    jobs = [dict(j, generation=gen_state(j), **{a: eval_state(j, a) for a in K.ARMS}) for j in K.jobs()]
    s = dict(stage='시작', started_kst=K.now(), pid=os.getpid(), jobs=jobs)
    if any(j['generation'] == 'failed' for j in jobs):
        s['stage'] = '중단: 이전 실패 기록 있음 (자동 재시도 없음)'; progress(s); return
    ok = schedule(s); s['generation_evaluation_finished_kst'] = K.now()
    if ok:
        s['stage'] = '요약 계산'; progress(s)
        with (K.RESULT / 'logs/summary.log').open('x') as f:
            ok = subprocess.run([str(K.EVAL_PY), str(K.ROOT / 'scripts/exp175_summary.py')], cwd=K.ROOT, env=C.env(0, True),
                                stdout=f, stderr=subprocess.STDOUT).returncode == 0
    s['stage'] = '생성·평가·요약 완료' if ok else '생성·평가 또는 요약 실패 있음'; s['finished_kst'] = K.now(); s['active'] = []; progress(s)


def self_test():
    js = K.jobs(); assert len(js) == 70 and len({(j['condition'], j['dataset'], j['rep']) for j in js}) == 70
    assert js[0]['dataset'] == 'california_housing' and js[1]['dataset'] == 'california_housing' and js[0]['rep'] == js[1]['rep'] == 0
    assert all(C.cores(s) for s in range(K.WORKERS)) and set(sum((C.cores(s) for s in range(K.WORKERS)), [])) == set(K.CORES)
    print('self-test ok', flush=True)


if __name__ == '__main__':
    {'run': run, 'self-test': self_test}[sys.argv[1]]()
