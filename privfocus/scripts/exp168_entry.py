"""EXP-168 process entry points (same arguments as the EXP-149/164/165 steps after the step name).

  release   (dpmm env)   exp168_atoms.release: special-value selection (1% of rho) + PrivTree on the remaining rows (9%)
  generate  (aim env)    exp164_entry.generate copied; lines that differ are marked # ATOM (state encoding with special
                         cells, state counts, decoding, records). The mechanism is the EXP-165 one: exp165_common.patch_mechanism
                         makes exp147_mechanism.build build exp165_mechanism.ResolutionAIM.
  evaluate  (privpgd env) exp149_evaluate.evaluate unchanged
No checkpoint: a private start is never retried.
"""
import argparse
import gc
import os
import resource
import sys
import time
import traceback
from pathlib import Path
import exp168_common as K


def _args(argv):
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True); p.add_argument('--rep', type=int, choices=range(5), default=0)
    p.add_argument('--public', action='store_true'); p.add_argument('--out'); p.add_argument('--release'); p.add_argument('--arm')
    return p.parse_args(argv)


def release(argv):
    C = K.patch()
    import numpy as np
    import pandas as pd
    import exp149_release as R
    import exp168_atoms as X
    a = _args(argv); assert a.dataset in C.DATASETS
    cfg = C.read(C.PROTOCOL) if a.public else C.verify()
    src = C.folder(a.dataset); schema, inverse = C.read(src / 'schema.json'), C.read(src / 'inverse.json')
    out = Path(a.out) if a.public else C.release_dir(a.dataset, a.rep); out.mkdir(parents=True, exist_ok=True)
    with (out / ('public_started.json' if a.public else 'private_started.json')).open('x') as f: f.write(C.now() + '\n')  # never retry a private start
    R.guard(src); t0 = time.monotonic(); journal = []
    frame = R.fixture(schema) if a.public else pd.read_csv(src / 'train.csv', dtype={c: str for c, f in schema['fields'].items() if f['type'] == 'cat'},
                                                           keep_default_na=False)[schema['columns']]
    try:
        if a.public: rng = np.random.default_rng(168)
        else:
            from exp102_baseline_secret_rng import SecretRNG
            rng = SecretRNG()
        rel = X.release(frame, schema, inverse, cfg['rho_total'], C.public_n(a.dataset), rng, journal)
        assert abs(rel['rho_tree_recomputed'] - C.TREE_FRACTION * cfg['rho_total']) < 1e-12 and abs(rel['rho_privtree'] - rel['rho_privtree_target']) < 1e-12
        if not a.public: assert rng.record is None and rng.calls['normal'] == (1 if rel['atom_selection']['candidates'] else 0)
        rel.update(experiment='EXP-168', dataset=a.dataset, rep=a.rep, public_fixture=a.public, journal=journal,
                   train_sha256=None if a.public else C.sha(src / 'train.csv'), protocol_sha256=C.sha(C.PROTOCOL),
                   private_rng='Gaussian counts: SecretRNG (OS entropy); PrivTree: OpenDP Laplace (OS entropy); not stored',
                   code='exp168_atoms.release', finished_kst=C.now(), seconds=time.monotonic() - t0, status='passed')
        C.save(out / 'release.json', rel)
        print('RELEASED', a.dataset, a.rep, rel['atoms'], {c: v['n_bins'] for c, v in rel['columns'].items()}, flush=True)
    except BaseException as e:
        C.save(out / 'release_failed.json', dict(error=repr(e), journal=journal, finished_kst=C.now())); raise


def generate(argv):
    C = K.patch(); K.K165.patch_mechanism(); K.K164.patch_mechanism()  # as exp165_entry.generate -> exp164_entry.generate
    import numpy as np
    import pandas as pd
    import exp149_generate as G
    import exp131_132_atoms as A
    import exp147_common as C147
    import exp168_atoms as X  # ATOM
    from exp149_release import fixture
    a = _args(argv); assert a.dataset in C.DATASETS
    cfg = C.read(C.PROTOCOL) if a.public else C.verify()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'
    slot = int(os.environ.get('EXP149_SLOT', '0')); os.sched_setaffinity(0, C.cores(slot))
    import jax
    from mbi import Domain, Dataset, estimation
    from cdp2adp import cdp_eps
    from exp102_baseline_secret_rng import SecretRNG
    from exp147_mechanism import build, ledger
    original = estimation.MirrorDescent.estimate
    def estimate(self, *args, **kw):
        value = original(self, *args, **kw); jax.clear_caches(); gc.collect(); return value
    estimation.MirrorDescent.estimate = estimate
    assert len(jax.devices()) == 1 and jax.devices()[0].platform == 'cpu'
    ds = a.dataset; src = C.folder(ds); schema, base_inv = C.read(src / 'schema.json'), C.read(src / 'inverse.json')
    rel_path = (Path(a.release) if a.public else C.release_dir(ds, a.rep)) / 'release.json'
    rel = C.read(rel_path); assert rel['status'] == 'passed' and rel['dataset'] == ds and rel['public_fixture'] == a.public
    base = Path(a.out) if a.public else C.RESULT / 'runs'
    out_u, out_m = C.run_dir(ds, 'PT_UNIF', a.rep, base), C.run_dir(ds, 'PT_MID', a.rep, base)
    out_u.mkdir(parents=True, exist_ok=True); out_m.mkdir(parents=True, exist_ok=True)
    n = 64 if a.public else cfg['synthetic_n'][ds]
    pairs = C147.doc_pairs(ds); assert [list(q) for q in pairs] == cfg['documentation_pairs'][ds]
    hp = dict(cfg['aim'])
    if a.public: hp.update(max_iters=2, rounds=len(schema['columns']) + 2)
    seed = C.SEED_BASE + a.rep
    meta = dict(experiment='EXP-168', dataset=ds, arm='PT_UNIF', rep=a.rep, seed=a.rep, label=C.LABELS['PT_UNIF'], status='running',  # ATOM
                started_kst=C.now(), public_fixture=a.public, protocol_sha256=C.sha(C.PROTOCOL), release_sha256=C.sha(rel_path),
                train_sha256=None if a.public else C.sha(src / 'train.csv'), native_output_n=n, backend='cpu', cores=sorted(os.sched_getaffinity(0)),
                pid=os.getpid(), automatic_retry=False, private_rng_seed_or_state_saved=False, decoding_seed=seed, sampling_seed=seed,
                actual_hyperparameters=hp, documentation_pairs=[list(q) for q in pairs], reserve_fraction_of_rho=cfg['reserve_fraction_of_rho'],
                coverage_strength=cfg['coverage_strength'], defer_coverage_annealing=cfg['defer_coverage_annealing'],
                resolution_levels=list(K.K165.LEVELS), late_level=K.K165.LATE_LEVEL, max_states=C.MAX_BINS,  # ATOM
                special_cells=rel.get('atoms', {}),  # ATOM
                code='exp168_entry.generate (exp164_entry.generate copied, # ATOM lines) + exp165_mechanism.ResolutionAIM')  # ATOM
    with (out_u / ('public_started.json' if a.public else 'private_started.json')).open('x') as f: f.write(C.now() + '\n')
    C.save(out_u / 'run_metadata.json', meta); t0 = time.monotonic()
    try:
        G.guard(src)
        frame = fixture(schema) if a.public else pd.read_csv(src / 'train.csv', dtype={c: str for c, f in schema['fields'].items() if f['type'] == 'cat'},
                                                             keep_default_na=False)[schema['columns']]
        if not a.public: assert A.baseline_encode(frame, schema, base_inv).equals(pd.read_csv(src / 'train_discrete.csv')[schema['columns']])
        inv = X.inverse_with_atoms(base_inv, rel); encoded = X.encode(frame, schema, inv)  # ATOM
        domain = X.domain(inv)  # ATOM
        assert all(encoded[c].between(0, domain[c] - 1).all() for c in schema['columns'])
        C.save(out_u / 'inverse.json', inv); C.save(out_u / 'domain.json', domain)
        work = [(tuple(x['columns']), x['weight']) for x in C.read(src / 'workload.json')['pairs']]
        dom = Domain.fromdict(domain); assert all(len(c) == 2 and w == 1. and dom.size(c) <= 10000 for c, w in work)
        rng = np.random.default_rng(164) if a.public else SecretRNG()
        mech = build(schema, inv, rng, hp, pairs, cfg['reserve_fraction_of_rho'], seed, cfg['coverage_strength'], cfg['defer_coverage_annealing'],
                     debit=lambda v: C.save(out_u / 'privacy_journal.json', v))
        rho_total = cfg['rho_total']; assert abs(mech.rho - rho_total) < 1e-12
        mech.rho = rho_total - rel['rho_tree_recomputed']
        assert abs(mech.rho - (1 - C.TREE_FRACTION) * rho_total) < 1e-12 and not mech.bounded
        model, synth = mech.run(Dataset(encoded.to_dict('list'), dom), work, n,
                                lambda v: C.save(out_u / 'generation_progress.json', dict(v, updated_kst=C.now())))
        del encoded, frame
        acc = ledger(mech); rho_aim = acc['rho_recomputed']; rho_used = rho_aim + rel['rho_tree_recomputed']
        cert = float(cdp_eps(rho_used, cfg['delta'])); assert cert <= 1 + 1e-9
        assert abs(rho_aim + acc['rho_unspent_reserve'] + rel['rho_tree_recomputed'] - rho_total) < 1e-10 * rho_total
        if not a.public: assert rng.record is None and rng.calls['normal'] == len(mech.measurements_saved) and rng.calls['choice'] == len(mech.round_audit)
        discrete = pd.DataFrame(synth.to_dict())[schema['columns']]
        discrete.to_csv(out_m / 'synthetic_discrete.csv.gz', index=False)
        decoding = {}  # ATOM
        for mode, out in (('UNIF', out_u), ('MID', out_m)):
            frame_out, decoding[mode] = X.decode(discrete, schema, inv, rel, mode, np.random.default_rng(seed))  # ATOM
            C.save(out / 'integrity.json', dict(G.integrity(frame_out, schema, n), special_cells=decoding[mode])); frame_out.to_csv(out / 'synthetic.csv', index=False)  # ATOM
        record = dict(acc, passed=True, formal_dp=not a.public, rho_total_target=rho_total, rho_tree=rel['rho_tree_recomputed'], rho_aim=rho_aim,
                      rho_used=rho_used, epsilon_upper_bound=cert, delta=cfg['delta'], adjacency='row add/remove', audit=mech.audit,
                      late_audit=mech.late_audit, dp_rng_calls=getattr(rng, 'calls', None), tree_columns=rel['k'], epsilon_per_tree_column=rel['epsilon_per_column'],
                      rho_atom_selection=rel['rho_atom_selection'], rho_privtree=rel['rho_privtree'],  # ATOM
                      decodings='PT_UNIF and PT_MID are post-processing of the same DP synthetic table (one DP release)')
        for out in (out_u, out_m): C.save(out / 'accounting.json', record)
        C.save(out_u / 'round_audit.json', mech.round_audit); C.save(out_u / 'coverage_audit.json', mech.coverage_audit)
        C.save(out_u / 'late_measurements.json', mech.late_audit)
        C.save(out_u / 'measurement_metadata.json', [{k: v for k, v in m.items() if k != 'noisy'} for m in mech.measurements_saved])
        np.savez_compressed(out_u / 'dp_measurements.npz', **{f'y{i:04d}': m['noisy'] for i, m in enumerate(mech.measurements_saved)})
        check = K.check_run(out_u); C.save(out_u / 'mixed_resolution_check.json', check)
        assert check['passed'], 'measurement resolution differs from the registered rule'
        meta.update(status='passed', output_n=n, synthetic_sha256=C.sha(out_u / 'synthetic.csv'), bins={c: v['n_bins'] for c, v in rel['columns'].items()},
                    states={c: v['states'] for c, v in rel['columns'].items()}, aim_rounds=len(mech.round_audit), late_pairs=mech.audit['late_pairs'],  # ATOM
                    mixed_resolution_check_passed=True)
        meta_m = dict(meta, arm='PT_MID', label=C.LABELS['PT_MID'], synthetic_sha256=C.sha(out_m / 'synthetic.csv'), same_dp_run_as=str(out_u), post_processing_only=True)
    except BaseException as e:
        meta.update(status='failed', error=repr(e)); traceback.print_exc(); raise
    finally:
        meta.update(finished_kst=C.now(), elapsed_seconds=time.monotonic() - t0, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        C.save(out_u / 'run_metadata.json', meta)
        if meta['status'] == 'passed': C.save(out_m / 'run_metadata.json', dict(meta_m, finished_kst=meta['finished_kst'], elapsed_seconds=meta['elapsed_seconds']))


def evaluate(argv):
    C = K.patch()
    import exp149_evaluate as E
    a = _args(argv); assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and a.arm in C.ARMS
    C.verify(evaluation=True); src = C.run_dir(a.dataset, a.arm, a.rep); meta = C.read(src / 'run_metadata.json')
    assert meta['status'] == 'passed' and meta['experiment'] == 'EXP-168' and meta['synthetic_sha256'] == C.sha(src / 'synthetic.csv')
    assert C.read(src / 'accounting.json')['passed'] and meta['train_sha256'] == C.sha(C.folder(a.dataset) / 'train.csv')
    out = C.eval_dir(a.dataset, a.arm, a.rep); out.mkdir(parents=True, exist_ok=False)
    E.evaluate(a.dataset, src / 'synthetic.csv', src / 'run_metadata.json', out, f'exp168_{a.dataset}_{a.arm}_rep{a.rep}', a.rep)


if __name__ == '__main__':
    {'release': release, 'generate': generate, 'evaluate': evaluate}[sys.argv[1]](sys.argv[2:])
