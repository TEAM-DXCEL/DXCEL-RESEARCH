"""EXP-168 supervisor: the EXP-164 supervisor (EXP-149 scheduler) with EXP-168 paths and entry points, then the summary.
  run | public | self-test
"""
import os
import subprocess
import sys
import exp168_common as K

C = K.patch()
import exp164_supervise as S164  # noqa: E402

S = S164.S
S164.ENTRY = str(C.ROOT / 'scripts/exp168_entry.py')
_progress = S.progress


def progress(s):
    _progress(s)
    text = C.PROGRESS.read_text().split('\n'); text[0] = '# EXP-168 · PrivTree + 특수값 전용 칸(0·−1, DP 확인) + PTRES 관계 측정 (7개 데이터셋, CPU)'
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
            ok = subprocess.run([str(C.EVAL_PY), str(C.ROOT / 'scripts/exp168_summary.py')], cwd=C.ROOT, env=C.env(0, True),
                                stdout=f, stderr=subprocess.STDOUT).returncode == 0
    s['stage'] = '생성·평가·요약 완료' if ok else '생성·평가 또는 요약 실패 있음'; s['finished_kst'] = C.now(); progress(s)


def public():
    """Public fixtures (half of the rows of every numeric column at its minimum, so 0-minimum columns have a 0 code)."""
    import numpy as np
    import pandas as pd
    S164.public()
    v = C.read(C.RESULT / 'tests/public_generation.json'); rows = {}
    for ds in C.DATASETS:
        out = C.RESULT / 'tests/public_generation' / ds; rel = C.read(out / 'release' / 'release.json')
        u = C.run_dir(ds, 'PT_UNIF', 0, out / 'runs'); inv = C.read(u / 'inverse.json'); dom = C.read(u / 'domain.json')
        assert abs(rel['rho_tree_recomputed'] - .1 * rel['rho_total']) < 1e-12 and abs(rel['rho_atom_selection'] - .01 * rel['rho_total']) < 1e-12
        for c, r in rel['columns'].items():
            assert inv[c].get('atoms', []) == r['atoms'] and dom[c] == r['states'] == len(r['atoms']) + r['n_bins'] <= 32, (ds, c)
        for arm in C.ARMS:
            syn = pd.read_csv(C.run_dir(ds, arm, 0, out / 'runs') / 'synthetic.csv'); disc = pd.read_csv(C.run_dir(ds, 'PT_MID', 0, out / 'runs') / 'synthetic_discrete.csv.gz')
            for c, atoms in rel['atoms'].items():
                ids = disc[c].to_numpy(); x = syn[c].to_numpy(float)
                assert np.array_equal(x[ids < len(atoms)], np.asarray(atoms)[ids[ids < len(atoms)]]), (ds, arm, c)
                left = C.read(C.run_dir(ds, arm, 0, out / 'runs') / 'integrity.json')['special_cells'][c]['collisions_left']
                assert (np.isin(x[ids >= len(atoms)], atoms).sum()) == left, (ds, arm, c)
        rows[ds] = dict(candidates=rel['atom_selection']['candidates'], threshold=rel['atom_selection']['threshold'], sigma=rel['atom_selection']['sigma'],
                        kept=rel['atoms'], states={c: r['states'] for c, r in rel['columns'].items()})
    v.update(special_cells=rows, passed=bool(v['passed']))
    C.save(C.RESULT / 'tests/public_generation.json', v); print(rows, flush=True)


if __name__ == '__main__':
    S.run = run
    {'run': run, 'public': public, 'self-test': S.self_test}[sys.argv[1]]()
