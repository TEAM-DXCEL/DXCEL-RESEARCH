"""EXP-149 step 2 (aim env, CPU): reference AIM on the PrivTree-binned Train, then two decodings.

- Train (existing AIM baseline input) is re-encoded with the released PrivTree edges; every other column, the schema and
  the workload are the baseline's. Check: re-encoding with the baseline inverse reproduces the frozen train_discrete.csv.
- AIM: third_party/aim-reference-exp022 AIM.run unchanged. LedgerAIM only records the cost of each private call
  (Gaussian 1/(2 sigma^2), L2 sensitivity 1; exponential mechanism eps^2/8) and sets rho = 90% of rho(eps 1, delta 1e-6).
- Outputs (post-processing of one DP synthetic table, public RNG seed 1490000+rep):
    PT_UNIF  value uniform inside the bin (integers: uniform over the integers in the bin)     <- benchmark default
    PT_MID   bin midpoint (integers: nearest integer inside the bin)                          <- as the existing AIM column
No checkpoint: a private start is never retried. Usage: exp149_generate.py --dataset adult --rep 0 [--public --out DIR]
"""
import argparse
import gc
import math
import os
import resource
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import exp149_common as C
import exp131_132_atoms as A
from exp149_release import fixture


def guard(source):
    """Generation may read only the AIM baseline Train (raw and its frozen discrete encoding); never Holdout/Test/raw."""
    import sys
    allowed = {(Path(source) / n).resolve() for n in ('train.csv', 'train_discrete.csv')}
    def check(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)): return
        q = Path(os.fsdecode(args[0])).resolve()
        if q.suffix.lower() in ('.csv', '.npz', '.parquet') and 'data' in q.parts and q not in allowed:
            raise PermissionError('Generation input forbidden: ' + str(q))
    sys.addaudithook(check)


def ledger_aim():
    """Reference AIM (third_party/aim-reference-exp022, unchanged); only records each private call's zCDP cost before making it."""
    from aim import AIM

    class LedgerAIM(AIM):
        def gaussian_noise(self, sigma, size):
            self.costs.append(dict(operation='gaussian', sigma=float(sigma), cells=int(size), rho=.5 / sigma ** 2))
            assert sum(x['rho'] for x in self.costs) <= self.rho * (1 + 1e-9), 'AIM budget exceeded'
            return super().gaussian_noise(sigma, size)

        def exponential_mechanism(self, qualities, epsilon, sensitivity=1., base_measure=None):
            self.costs.append(dict(operation='exponential', epsilon=float(epsilon), rho=epsilon ** 2 / 8))
            assert sum(x['rho'] for x in self.costs) <= self.rho * (1 + 1e-9), 'AIM budget exceeded'
            return super().exponential_mechanism(qualities, epsilon, sensitivity, base_measure)
    return LedgerAIM


def binned_inverse(base_inverse, release):
    inv = {k: dict(v) for k, v in base_inverse.items()}
    for c, r in release['columns'].items():
        e = np.asarray(r['edges'], float)
        inv[c] = dict(kind='bin', edges=r['edges'], centers=((e[:-1] + e[1:]) / 2).tolist(), integer=r['integer'], source='EXP-149 PrivTree release')
    return inv


def int_range(lo, hi):
    """Integers inside the half-open bin [lo, hi)."""
    return math.ceil(lo), math.ceil(hi) - 1


def decode(discrete, schema, inv, release, mode, rng):
    out = {}
    for c in schema['columns']:
        info = inv[c]; ids = np.asarray(discrete[c], dtype=np.int64)
        if info['kind'] == 'cat': out[c] = np.asarray(info['values'], dtype=object)[ids]; continue
        if info['kind'] == 'integer': out[c] = ids + info['min']; continue
        f = schema['fields'][c]; e = np.asarray(info['edges'], float); lo, hi = e[ids], e[ids + 1]
        if c not in release['columns']:  # not possible for eligible columns; keep the baseline rule
            out[c] = np.asarray(info['centers'])[ids]; continue
        if f['type'] == 'int':
            a = np.ceil(lo); b = np.ceil(hi) - 1; mid = (lo + hi) / 2; empty = b < a
            pick = np.clip(np.rint(mid), a, np.maximum(a, b)) if mode == 'MID' else a + np.floor(rng.random(len(ids)) * (np.maximum(b, a) - a + 1))
            pick = np.where(empty, np.rint(mid), pick)
            out[c] = np.clip(pick, f['min'], f['max']).astype(np.int64)
        else:
            v = (lo + hi) / 2 if mode == 'MID' else lo + rng.random(len(ids)) * (hi - lo)
            out[c] = np.clip(v, f['min'], f['max'])
    return pd.DataFrame(out)[schema['columns']]


def integrity(frame, schema, n):
    assert len(frame) == n and list(frame.columns) == schema['columns']
    for c, f in schema['fields'].items():
        if f['type'] == 'cat': assert frame[c].astype(str).isin(f['categories']).all(), c
        else:
            v = frame[c].to_numpy(float); assert np.isfinite(v).all() and v.min() >= f['min'] and v.max() <= f['max'], c
            if f['type'] == 'int': assert np.array_equal(v, np.rint(v)), c
    return dict(passed=True, rows=n, columns=len(schema['columns']))


def run(a):
    cfg = C.read(C.PROTOCOL) if a.public else C.verify()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'
    slot = int(os.environ.get('EXP149_SLOT', '0')); os.sched_setaffinity(0, C.cores(slot))
    import jax
    from mbi import Domain, Dataset, estimation
    from cdp2adp import cdp_eps
    from exp102_baseline_secret_rng import SecretRNG
    original = estimation.MirrorDescent.estimate
    def estimate(self, *args, **kw):  # EXP-087/088/102 CPU recipe: free compiled executables after every fit
        value = original(self, *args, **kw); jax.clear_caches(); gc.collect(); return value
    estimation.MirrorDescent.estimate = estimate

    LedgerAIM = ledger_aim()

    assert len(jax.devices()) == 1 and jax.devices()[0].platform == 'cpu'
    src = C.folder(a.dataset); schema, base_inv = C.read(src / 'schema.json'), C.read(src / 'inverse.json')
    rel_path = (Path(a.release) if a.public else C.release_dir(a.dataset, a.rep)) / 'release.json'
    release = C.read(rel_path); assert release['status'] == 'passed' and release['dataset'] == a.dataset and release['public_fixture'] == a.public
    base = Path(a.out) if a.public else C.RESULT / 'runs'
    out_u, out_m = C.run_dir(a.dataset, 'PT_UNIF', a.rep, base), C.run_dir(a.dataset, 'PT_MID', a.rep, base)
    out_u.mkdir(parents=True, exist_ok=True); out_m.mkdir(parents=True, exist_ok=True)
    n = 64 if a.public else cfg['synthetic_n'][a.dataset]
    meta = dict(experiment='EXP-149', dataset=a.dataset, arm='PT_UNIF', rep=a.rep, seed=a.rep, label=C.LABELS['PT_UNIF'], status='running',
                started_kst=C.now(), public_fixture=a.public, protocol_sha256=C.sha(C.PROTOCOL), release_sha256=C.sha(rel_path),
                train_sha256=None if a.public else C.sha(src / 'train.csv'), native_output_n=n, backend='cpu', cores=sorted(os.sched_getaffinity(0)),
                pid=os.getpid(), automatic_retry=False, private_rng_seed_or_state_saved=False, decoding_seed=C.SEED_BASE + a.rep)
    with (out_u / ('public_started.json' if a.public else 'private_started.json')).open('x') as f: f.write(C.now() + '\n')
    C.save(out_u / 'run_metadata.json', meta); t0 = time.monotonic()
    try:
        guard(src)
        frame = fixture(schema) if a.public else pd.read_csv(src / 'train.csv', dtype={c: str for c, f in schema['fields'].items() if f['type'] == 'cat'},
                                                             keep_default_na=False)[schema['columns']]
        if not a.public: assert A.baseline_encode(frame, schema, base_inv).equals(pd.read_csv(src / 'train_discrete.csv')[schema['columns']])
        inv = binned_inverse(base_inv, release); encoded = A.baseline_encode(frame, schema, inv)
        domain = {c: len(v['values']) if v['kind'] == 'cat' else int(v['max'] - v['min'] + 1) if v['kind'] == 'integer' else len(v['edges']) - 1
                  for c, v in inv.items()}
        assert all(encoded[c].between(0, domain[c] - 1).all() for c in schema['columns'])
        C.save(out_u / 'inverse.json', inv); C.save(out_u / 'domain.json', domain)
        hp = dict(cfg['aim'])
        if a.public: hp.update(max_iters=2, rounds=len(schema['columns']))
        rng = np.random.default_rng(149) if a.public else SecretRNG()
        mech = LedgerAIM(1., cfg['delta'], prng=rng, max_model_size=hp['max_model_size'], max_iters=hp['max_iters'], rounds=hp['rounds'])
        mech.costs = []; mech.rho = C.read(C.PROTOCOL)['rho_total'] * (1 - C.TREE_FRACTION)
        assert mech.bounded is False and mech.prng is rng
        work = [(tuple(x['columns']), x['weight']) for x in C.read(src / 'workload.json')['pairs']]
        np.random.seed(C.SEED_BASE + a.rep)  # public sampling RNG of the PGM draw
        model, synth = mech.run(Dataset(encoded.to_dict('list'), Domain.fromdict(domain)), work, num_synth_rows=n)
        rho_aim = sum(x['rho'] for x in mech.costs); rho_total = release['rho_tree_recomputed'] + rho_aim
        assert abs(rho_aim - mech.rho) < 1e-9 * mech.rho, (rho_aim, mech.rho)
        cert = float(cdp_eps(rho_total, cfg['delta'])); assert cert <= 1 + 1e-9
        if not a.public: assert rng.calls['normal'] == sum(x['operation'] == 'gaussian' for x in mech.costs) and rng.calls['choice'] >= 1
        discrete = pd.DataFrame(synth.to_dict())[schema['columns']]
        discrete.to_csv(out_m / 'synthetic_discrete.csv.gz', index=False)
        for mode, out in (('UNIF', out_u), ('MID', out_m)):
            frame_out = decode(discrete, schema, inv, release, mode, np.random.default_rng(C.SEED_BASE + a.rep))
            C.save(out / 'integrity.json', integrity(frame_out, schema, n)); frame_out.to_csv(out / 'synthetic.csv', index=False)
        acc = dict(passed=True, formal_dp=not a.public, rho_total_target=C.read(C.PROTOCOL)['rho_total'], rho_tree=release['rho_tree_recomputed'],
                   rho_aim=rho_aim, rho_used=rho_total, epsilon_upper_bound=cert, delta=cfg['delta'], adjacency='row add/remove',
                   aim_gaussian=sum(x['operation'] == 'gaussian' for x in mech.costs), aim_selection=sum(x['operation'] == 'exponential' for x in mech.costs),
                   dp_rng_calls=getattr(rng, 'calls', None), tree_columns=release['k'], epsilon_per_tree_column=release['epsilon_per_column'],
                   decodings='PT_UNIF and PT_MID are post-processing of the same DP synthetic table (one DP release)')
        for out in (out_u, out_m): C.save(out / 'accounting.json', acc)
        C.save(out_u / 'aim_costs.json', mech.costs)
        meta.update(status='passed', output_n=n, synthetic_sha256=C.sha(out_u / 'synthetic.csv'), bins={c: v['n_bins'] for c, v in release['columns'].items()},
                    aim_rounds=acc['aim_selection'])
        meta_m = dict(meta, arm='PT_MID', label=C.LABELS['PT_MID'], synthetic_sha256=C.sha(out_m / 'synthetic.csv'), same_dp_run_as=str(out_u), post_processing_only=True)
    except BaseException as e:
        meta.update(status='failed', error=repr(e)); traceback.print_exc(); raise
    finally:
        meta.update(finished_kst=C.now(), elapsed_seconds=time.monotonic() - t0, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        C.save(out_u / 'run_metadata.json', meta)
        if meta['status'] == 'passed': C.save(out_m / 'run_metadata.json', dict(meta_m, finished_kst=meta['finished_kst'], elapsed_seconds=meta['elapsed_seconds']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--dataset', choices=C.DATASETS, required=True)
    p.add_argument('--rep', type=int, choices=range(5), default=0); p.add_argument('--public', action='store_true')
    p.add_argument('--out'); p.add_argument('--release'); run(p.parse_args())
