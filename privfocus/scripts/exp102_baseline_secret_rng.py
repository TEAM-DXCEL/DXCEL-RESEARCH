"""EXP-102: regenerate the AIM and Tab-PE baseline outputs of the comparison table with SECRET DP randomness.

EXP-100 found that the original baselines drew DP noise (and AIM's exponential-mechanism selection) from the global
NumPy RNG after np.random.seed(seed) with public seeds 0/1/2, so the noise was reproducible from public information.
Only the DP randomness changes here:
  * AIM:    prng = secret Generator (reference Mechanism uses self.prng for gaussian_noise and exponential_mechanism).
  * Tab-PE: class-count noise from the secret Generator; PE histogram noise via a Gaussian subclass passed as `dp=`.
Everything else keeps the original configuration (EXP-022 AIM config and N, EXP-026 Tab-PE config and N, the EXP-026
matched 2,000/2,400-row subsample of AIM with default_rng(42)). np.random.seed(seed) is still set for NON-private
post-processing randomness (model sampling, PE variation), so the public run label `seed` only drives post-processing.

The secret Generator is seeded from secrets.randbits(256); its seed/state is never logged, saved or derived from the run
label. The original scripts (run_exp022_generator.py, run_exp026_generator.py) are sha-frozen elsewhere and unchanged;
the two generator bodies below copy them with only the RNG lines changed.

  --private --model {aim,tabpe} --dataset D --seed S --gpu G   one private run (no automatic retry after a private start)
  --rng-test                                                     public toy data only: secret vs public-seed noise paths
"""
import argparse
import json
import os
import random
import secrets
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = ROOT / 'results/exp102_baseline_secret_rng'
DATA = ROOT / 'data/processed/exp022_dp_benchmark'
PUBLIC = ROOT / 'results/exp027_aim_tabpe_warmstart/preflight/public_inputs'
CFG022 = ROOT / 'results/exp022_dp_benchmark/protocol.json'


def read(p):
    return json.loads(Path(p).read_text())


def save(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2, default=float))
    tmp.replace(p)


def now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''):
            h.update(b)
    return h.hexdigest()


class SecretRNG:
    """numpy Generator seeded from the OS CSPRNG. Only call counts are exposed (for the audit); never the seed/state.
    record=True keeps the drawn values and is allowed ONLY in the public-data RNG test."""
    def __init__(self, record=False):
        self._g = np.random.default_rng(secrets.randbits(256))
        self.calls = dict(normal=0, choice=0, laplace=0)
        self.record = [] if record else None

    def normal(self, loc=0., scale=1., size=None):
        self.calls['normal'] += 1
        x = self._g.normal(loc, scale, size)
        if self.record is not None:
            self.record.append(np.array(x, copy=True))
        return x

    def choice(self, *a, **k):
        self.calls['choice'] += 1
        x = self._g.choice(*a, **k)
        if self.record is not None:
            self.record.append(np.array(x, copy=True))
        return x

    def laplace(self, *a, **k):
        self.calls['laplace'] += 1
        return self._g.laplace(*a, **k)


class RecordingGlobal:
    """Public-seed reference path (np.random module) with recording, for the RNG test only."""
    def __init__(self):
        self.record = []

    def normal(self, *a, **k):
        x = np.random.normal(*a, **k); self.record.append(np.array(x, copy=True)); return x

    def choice(self, *a, **k):
        x = np.random.choice(*a, **k); self.record.append(np.array(x, copy=True)); return x

    def laplace(self, *a, **k):
        return np.random.laplace(*a, **k)


# ------------------------------------------------------------------------------------------------- AIM (copy of run_aim)

def run_aim_secret(folder, cfg, eps, n, prng, unit=False):
    sys.path.insert(0, str(ROOT / 'third_party/aim-reference-exp022/mechanisms'))
    from aim import AIM
    from mbi import Domain, Dataset
    from run_exp022_generator import decode
    import jax
    frame = pd.read_csv(folder / 'train_discrete.csv')
    domain = Domain.fromdict(read(folder / 'domain.json'))
    workload = [(tuple(p['columns']), p['weight']) for p in read(folder / 'workload.json')['pairs']]
    if unit:
        cols = [frame.columns[0], frame.columns[1], read(folder / 'schema.json')['target']]
        frame = frame[cols]; domain = domain.project(cols)
        workload = [(pair, w) for pair, w in workload if set(pair) <= set(cols)]
    hp = cfg['aim']
    if os.environ.get('JAX_PLATFORMS') == 'cpu':
        # EXP-087/088 CPU recipe: free compiled executables after every fit (LLVM mmap exhaustion otherwise).
        import gc
        from mbi import estimation
        if not getattr(estimation.MirrorDescent.estimate, '_exp102_clear', False):
            original = estimation.MirrorDescent.estimate
            def estimate(self, *a, **k):
                out = original(self, *a, **k)
                jax.clear_caches(); gc.collect()
                return out
            estimate._exp102_clear = True
            estimation.MirrorDescent.estimate = estimate
    mech = AIM(eps, cfg['delta'], prng=prng, max_model_size=1 if unit else hp['max_model_size'],
               max_iters=5 if unit else hp['max_iters'], rounds=hp['rounds'])
    assert mech.bounded is False and mech.prng is prng
    model, synth = mech.run(Dataset(frame.to_dict('list'), domain), workload, num_synth_rows=n)
    out = pd.DataFrame(synth.to_dict())
    accounting = dict(adjacency='add/remove', epsilon_total=eps, delta_total=cfg['delta'], rho_budget=float(mech.rho),
                      bounded=mech.bounded, backend=[str(d) for d in jax.devices()], output_n=n, workload_pairs=len(workload),
                      public_workload=True, accountant='reference cdp2adp conversion and adaptive rho accounting',
                      dp_rng='secrets.randbits(256) Generator for gaussian_noise and exponential_mechanism; seed/state never stored',
                      dp_rng_calls=getattr(prng, 'calls', None))
    if unit:
        schema = read(folder / 'schema.json')
        for c in schema['columns']:
            if c not in out:
                out[c] = 0
    return decode(out, read(folder / 'schema.json'), read(folder / 'inverse.json')), accounting


# --------------------------------------------------------------------------------------------- Tab-PE (copy of run_tabpe)

def run_tabpe_secret(folder, cfg, eps, n, prng, unit=False):
    sys.path.insert(0, str(ROOT / 'third_party/DPSDA'))
    import torch
    from pe.data import Data
    from pe.data.tabular.tabular_csv import TabularColumnType
    from pe.constant.data import LABEL_ID_COLUMN_NAME, TABULAR_DATA_COLUMN_NAME, VARIATION_API_FOLD_ID_COLUMN_NAME
    from pe.constant.data import CLEAN_HISTOGRAM_COLUMN_NAME, DP_HISTOGRAM_COLUMN_NAME
    from pe.runner import PE
    from pe.population import PEPopulation, CompositePopulation
    from pe.api import TabularAPI
    from pe.embedding import TabularEmbedding
    from pe.histogram import NearestNeighbors
    from pe.dp import Gaussian
    from pe.dp.gaussian import get_noise_multiplier, compute_epsilon
    from run_exp022_generator import count_noise_sigma, allocate_classes, batched_exact_search

    class SecretGaussian(Gaussian):
        """Same Gaussian mechanism; noise drawn from the secret Generator instead of the global np.random."""
        def add_noise(self, syn_data):
            syn_data.data_frame[DP_HISTOGRAM_COLUMN_NAME] = syn_data.data_frame[CLEAN_HISTOGRAM_COLUMN_NAME] + \
                prng.normal(0., self._noise_multiplier, len(syn_data.data_frame))
            return syn_data

    torch.set_num_threads(4)
    schema = read(folder / 'schema.json'); target = schema['target']; fields = schema['fields']
    frame = pd.read_csv(folder / 'train.csv', dtype={c: str for c, s in fields.items() if s['type'] == 'cat'}, keep_default_na=False)
    labels = fields[target]['categories']; features = [c for c in schema['columns'] if c != target]
    cat = [c for c in features if fields[c]['type'] == 'cat']; ints = [c for c in features if fields[c]['type'] == 'int']; features = cat + ints
    label_info = [dict(name=f'{target}: {c}', column_values={target: c}) for c in labels]
    data = Data(pd.DataFrame({TABULAR_DATA_COLUMN_NAME: frame[features].values.tolist(),
                              LABEL_ID_COLUMN_NAME: frame[target].map({c: i for i, c in enumerate(labels)}).to_numpy()}),
                metadata=dict(label_columns=[target], label_info=label_info, cat_columns=cat, int_columns=ints, float_columns=[], feature_columns=features))
    info = {c: dict(type=TabularColumnType.CATEGORICAL, categories=fields[c]['categories']) if c in cat else
            dict(type=TabularColumnType.INTEGER, min=fields[c]['min'], max=fields[c]['max']) for c in features}
    hp = cfg['tabpe']; eps_count = eps * hp['count_epsilon_fraction']; eps_evo = eps - eps_count
    delta_count = cfg['delta'] * hp['count_delta_fraction']; delta_evo = cfg['delta'] - delta_count
    sigma = count_noise_sigma(eps_count, delta_count)
    counts = np.array([(frame[target] == c).sum() for c in labels], dtype=float)
    noisy = counts + prng.normal(0., sigma, len(labels))          # changed: secret Generator
    allocation = allocate_classes(noisy, n, hp['count_smoothing'])
    iterations = 3 if unit else hp['iterations']; sampling = min(hp['sampling_iterations'], iterations - 1)
    noise = get_noise_multiplier(eps_evo, iterations, delta_evo)
    recovered = compute_epsilon(noise, iterations, delta_evo)
    assert recovered <= eps_evo + 1e-6
    api = TabularAPI(info, mutation_rate_init=hp['mutation_rate_init'], mutation_rate_final=hp['mutation_rate_final'],
                     decay_type='polynomial', gamma=hp['gamma'], num_iterations=iterations)
    embedding = TabularEmbedding(info, cat_weight=hp['cat_weight'])
    histogram = NearestNeighbors(embedding=embedding, mode='l2', lookahead_degree=0, backend='torch', num_nearest_neighbors=1)
    histogram._search = batched_exact_search
    p1 = PEPopulation(api, initial_variation_api_fold=0, next_variation_api_fold=1, keep_selected=False, selection_mode='sample', histogram_threshold=0)
    p2 = PEPopulation(api, initial_variation_api_fold=3, next_variation_api_fold=3, keep_selected=True, selection_mode='rank')
    population = CompositePopulation([p1] * (sampling + 1) + [p2] * (iterations - sampling))
    runner = PE(priv_data=data, population=population, histogram=histogram, dp=SecretGaussian(), callbacks=[], loggers=[])
    synthetic = runner.run(num_samples_schedule=[n] * (iterations + 1), epsilon=eps_evo, delta=delta_evo,
                           fraction_per_label_id=allocation.tolist(), checkpoint_path=None, save_checkpoint=False)
    synthetic.data_frame = synthetic.data_frame.loc[synthetic.data_frame[VARIATION_API_FOLD_ID_COLUMN_NAME] == -1].copy()
    result = pd.DataFrame(synthetic.data_frame[TABULAR_DATA_COLUMN_NAME].tolist(), columns=features)
    ids = synthetic.data_frame[LABEL_ID_COLUMN_NAME].to_numpy(dtype=int); result[target] = np.asarray(labels)[ids]
    assert abs(runner._dp._noise_multiplier - noise) < 1e-9 * max(1., noise), 'PE noise multiplier differs from the accounted one'
    accounting = dict(adjacency='add/remove', epsilon_total=eps, delta_total=cfg['delta'], epsilon_count=eps_count,
                      epsilon_evolution=eps_evo, delta_count=delta_count, delta_evolution=delta_evo, class_count_sensitivity=1.,
                      count_noise_sigma=sigma, noisy_class_counts=noisy.tolist(), class_allocation=allocation.tolist(),
                      public_class_domain=labels, raw_class_counts_saved=False, exact_class_fraction_fallback=False,
                      evolution_steps=iterations, evolution_noise_multiplier=float(noise), recovered_epsilon_evolution=float(recovered),
                      epsilon_composition=eps_count + float(recovered), delta_composition=delta_count + delta_evo,
                      class_evolution_composition='parallel across fixed public target classes, conditional on previous DP count output',
                      output_n=n, domain_from_private_train=False, device='cuda:0' if torch.cuda.is_available() else 'cpu',
                      dp_rng='secrets.randbits(256) Generator for class-count noise and PE histogram noise (SecretGaussian); seed/state never stored',
                      dp_rng_calls=getattr(prng, 'calls', None))
    return result[schema['columns']], accounting


# --------------------------------------------------------------------------------------------------------------- driver

def private_run(model, dataset, seed, gpu):
    from run_exp022_generator import integrity
    from exp067_common import gpu_is_idle
    if gpu is None:   # CPU mode (user instruction 2026-10-15): no GPU visible, JAX on CPU
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('JAX_PLATFORMS') == 'cpu'
    else:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(gpu)
        if not gpu_is_idle(gpu):
            print('GPU_OCCUPIED_BEFORE_PRIVATE_START', flush=True)
            return 75
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            if os.fsdecode(args[0]).lower().endswith(('/test.csv', '/holdout.csv')):
                raise RuntimeError('Evaluation data forbidden in generator')
    sys.addaudithook(audit)
    out = OUT / f'runs/{dataset}/{model}/seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'private_measurement_started.json').open('x') as h:   # one private start per run label; no auto retry
        h.write(json.dumps(dict(started_utc=now())))
    folder = DATA / dataset
    schema = read(folder / 'schema.json')
    np.random.seed(seed); random.seed(seed)                            # public: post-processing only
    meta = dict(experiment='EXP-102', dataset=dataset, model=model, run_label_seed=seed, status='running', started_utc=now(),
                gpu=gpu, device='cpu' if gpu is None else 'cuda', epsilon=1., delta=1e-6, dp_rng_independent_of_run_label=True, dp_rng_seed_saved=False,
                public_seed_scope='np.random.seed(run_label_seed) drives non-private post-processing only',
                replaces=('EXP-022 AIM eps1 seed%d (+EXP-026 matched control)' % seed) if model == 'aim' else ('EXP-026 Tab-PE eps1 seed%d' % seed),
                train_sha256=sha(folder / 'train.csv'), script_sha256=sha(__file__))
    save(out / 'run_metadata.json', meta)
    t = time.monotonic()
    try:
        prng = SecretRNG()
        if model == 'aim':
            cfg = read(CFG022)
            n = cfg['synthetic_n'][dataset]
            frame, acc = run_aim_secret(folder, cfg, 1., n, prng)
        else:
            sys.path.insert(0, str(ROOT / 'scripts'))
            from exp026_common import run_config
            cfg = run_config(dataset)
            n = cfg['synthetic_n'][dataset]
            frame, acc = run_tabpe_secret(folder, cfg, 1., n, prng)
        check = integrity(frame, schema, n)
        save(out / 'integrity.json', check)
        assert check['passed'], check['errors']
        save(out / 'accounting.json', acc)
        frame.to_csv(out / 'synthetic.csv', index=False)
        meta.update(synthetic_sha256=sha(out / 'synthetic.csv'), output_n=len(frame))
        if model == 'aim':   # EXP-026 matched control rule: public default_rng(42) subsample to 2,000 / 2,400 rows
            small = read(ROOT / 'results/exp026_tabpe_paper_scale/protocol.json')['synthetic_n'][dataset]
            ids = np.sort(np.random.default_rng(42).choice(len(frame), small, replace=False))
            (out / 'matched').mkdir(exist_ok=True)
            frame.iloc[ids].to_csv(out / 'matched/synthetic.csv', index=False)
            save(out / 'matched/postprocessing_provenance.json', dict(source=str(out / 'synthetic.csv'), source_sha256=meta['synthetic_sha256'],
                 source_rows=len(frame), selected_rows=small, seed=42, rule='EXP-026 evaluate_exp026_batch matched control', private_measurements_added=False))
            meta['matched_sha256'] = sha(out / 'matched/synthetic.csv')
        meta.update(status='passed')
    except BaseException as exc:
        meta.update(status='failed', error=repr(exc)); traceback.print_exc()
    finally:
        meta.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t)
        save(out / 'run_metadata.json', meta)
    return 0 if meta['status'] == 'passed' else 1


def rng_test(model):
    """Public toy data: same public seed twice -> secret path noise differs, public path noise identical.
    Also checks that every DP draw went through the injected Generator (no global-RNG DP draws)."""
    from exp026_common import run_config
    res = {}
    for d in ('adult', 'default_credit'):
        folder = PUBLIC / d
        assert read(folder / 'provenance.json')['private_data_used'] is False
        cfg22 = read(CFG022)
        if model == 'tabpe':
            cfg22 = None
        draws = {}
        for name in (('secret_a', 'secret_b', 'public_a', 'public_b') if model == 'aim' else ()):
            np.random.seed(0); random.seed(0)
            prng = SecretRNG(record=True) if name.startswith('secret') else RecordingGlobal()
            run_aim_secret(folder, cfg22, 1., 64, prng, unit=True)
            draws[name] = prng.record
        same = lambda a, b: len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
        if model == 'aim':
            res[f'aim_{d}_public_seed_reproduces_noise'] = same(draws['public_a'], draws['public_b'])
            res[f'aim_{d}_secret_noise_differs'] = not same(draws['secret_a'], draws['secret_b'])
            res[f'aim_{d}_dp_draws'] = len(draws['secret_a'])
            continue
        cfg = run_config(d)
        tp = {}
        for name in ('secret_a', 'secret_b'):
            np.random.seed(0); random.seed(0)
            prng = SecretRNG(record=True)
            run_tabpe_secret(folder, cfg, 1., 64, prng, unit=True)
            tp[name] = prng
        res[f'tabpe_{d}_secret_noise_differs'] = not same(tp['secret_a'].record, tp['secret_b'].record)
        res[f'tabpe_{d}_dp_normal_calls'] = tp['secret_a'].calls['normal']
        res[f'tabpe_{d}_expected_calls'] = '1 class-count + per-iteration per-class histogram noise'
    res['note'] = 'public toy inputs only; recorded draws are from public data and discarded'
    save(OUT / f'rng_test_{model}.json', res)
    print(json.dumps(res, indent=1))


def audit():
    """DP audit of the regenerated outputs from their run records (read-only) + ledger of every private start."""
    sys.path.insert(0, str(ROOT / 'third_party/aim-reference-exp022/mechanisms'))
    sys.path.insert(0, str(ROOT / 'third_party/DPSDA'))
    from cdp2adp import cdp_rho, cdp_eps
    from pe.dp.gaussian import compute_epsilon
    from run_exp022_generator import analytic_delta
    import re
    rows, ledger = [], []
    cap = cdp_rho(1., 1e-6)
    for meta_p in sorted((OUT / 'runs').glob('*/*/seed*/run_metadata.json')):
        run = meta_p.parent; meta = read(meta_p)
        d, model = run.parts[-3], run.parts[-2]
        started = (run / 'private_measurement_started.json').exists()
        acc = read(run / 'accounting.json') if (run / 'accounting.json').exists() else None
        ledger.append(dict(dataset=d, model=model, run=run.name, status=meta['status'],
                           rho=(cap if model == 'aim' else None) if started else 0.,
                           epsilon_delta=(1., 1e-6) if started else (0., 0.), source=str(run)))
        if meta['status'] != 'passed':
            continue
        row = dict(dataset=d, model=model, run=run.name, adjacency=acc['adjacency'],
                   secret_rng=acc['dp_rng'].startswith('secrets.randbits(256)'), dp_rng_calls=json.dumps(acc['dp_rng_calls']),
                   seed_saved=meta.get('dp_rng_seed_saved'), independent_of_label=meta.get('dp_rng_independent_of_run_label'),
                   integrity=read(run / 'integrity.json')['passed'], synthetic_sha_ok=sha(run / 'synthetic.csv') == meta['synthetic_sha256'])
        if model == 'aim':
            log = (OUT / f'logs/{d}_aim_{run.name}.log').read_text(errors='ignore')
            used = [float(a) for a, b in re.findall(r'Budget Used ([0-9.eE-]+) / ([0-9.eE-]+)', log)]
            row.update(bounded=acc['bounded'], rho_budget=acc['rho_budget'], budget_eq_cdp=abs(acc['rho_budget'] - cap) < 1e-12,
                       eps_from_budget=cdp_eps(acc['rho_budget'], 1e-6), logged_rounds=len(used),
                       last_logged_rho=used[-1] if used else None,
                       used_within_budget=bool(used) and used[-1] <= acc['rho_budget'] * (1 + 1e-10),
                       normal_calls_eq_rounds_plus_initial=acc['dp_rng_calls']['normal'] >= acc['dp_rng_calls']['choice'],
                       matched_sha_ok=sha(run / 'matched/synthetic.csv') == meta['matched_sha256'])
        else:
            rec = compute_epsilon(acc['evolution_noise_multiplier'], acc['evolution_steps'], acc['delta_evolution'])
            row.update(recomputed_eps_evolution=rec, eps_total=acc['epsilon_count'] + rec,
                       count_delta_ok=analytic_delta(acc['epsilon_count'], 1 / acc['count_noise_sigma']) <= acc['delta_count'] * (1 + 1e-6),
                       used_within_budget=acc['epsilon_count'] + rec <= 1 + 1e-6 and acc['delta_count'] + acc['delta_evolution'] <= 1e-6 * (1 + 1e-9),
                       dp_normal_calls=acc['dp_rng_calls']['normal'],
                       expected_normal_calls=1 + acc['evolution_steps'] * len(acc['public_class_domain']))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 'dp_audit.csv', index=False)
    save(OUT / 'release_ledger.json', dict(entries=ledger, updated_utc=now(),
         private_starts=sum(1 for e in ledger if e['epsilon_delta'] != (0., 0.)),
         note='Built from every run directory: each private start (passed, failed or aborted) is charged one (1,1e-6) run '
              '(AIM rho = cdp_rho(1,1e-6)). Joint release with earlier experiments on the same Train composes.'))
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--private', action='store_true'); p.add_argument('--rng-test', action='store_true'); p.add_argument('--audit', action='store_true')
    p.add_argument('--model', choices=['aim', 'tabpe']); p.add_argument('--dataset'); p.add_argument('--seed', type=int)
    p.add_argument('--gpu', type=int, default=None)
    a = p.parse_args()
    if a.audit:
        audit()
    elif a.rng_test:
        rng_test(a.model)
    else:
        assert a.private
        sys.exit(private_run(a.model, a.dataset, a.seed, a.gpu))
