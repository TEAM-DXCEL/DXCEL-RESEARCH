"""Read-only EXP165 DP-transcript availability/accounting audit.

Only existing DP releases/transcripts are inspected. No Train/Holdout/Test,
synthetic tables, non-DP measurements, LLM calls or model fits. This is NOT
proof of exact fitted-model reconstruction. No inspected statistics are put
in the public RAG input directory.
"""
import json
import math
from pathlib import Path

import numpy as np
import exp169_public_rag as R

PARENT = R.ROOT / 'results/exp165_privtree_resolution_selection'


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-12):
        raise ValueError(f'accounting/metadata mismatch: {a} != {b}')


def run():
    rows = []
    cfg = R.read(PARENT / 'protocol.json')
    frozen = R.read(PARENT / 'freeze_record.json')
    if R.sha(PARENT / 'protocol.json') != frozen['protocol_sha256']:
        raise ValueError('parent protocol differs from original freeze')
    checked_source = 0
    for rel, expected in frozen['generation_sha256'].items():
        if rel.endswith('.py'):
            if R.sha(R.ROOT / rel) != expected:
                raise ValueError('parent frozen source changed: ' + rel)
            checked_source += 1
    hashes = {}
    for ds in R.INPUTS:
        for rep in range(5):
            p = PARENT / 'runs' / ds / 'PT_UNIF' / f'rep{rep}'
            required = ['domain.json', 'inverse.json', 'measurement_metadata.json', 'dp_measurements.npz',
                        'round_audit.json', 'late_measurements.json', 'accounting.json', 'run_metadata.json']
            for n in required:
                hashes[str((p / n).relative_to(R.ROOT))] = R.sha(p / n)
            meta = R.read(p / 'run_metadata.json')
            if meta['status'] != 'passed' or meta['public_fixture']:
                raise ValueError('invalid parent completion: ' + str(p))
            if meta['protocol_sha256'] != frozen['protocol_sha256']:
                raise ValueError('run protocol mismatch')
            ms = R.read(p / 'measurement_metadata.json')
            rounds, late = R.read(p / 'round_audit.json'), R.read(p / 'late_measurements.json')
            domain, acc = R.read(p / 'domain.json'), R.read(p / 'accounting.json')
            n0 = len(ms) - len(rounds) - len(late)
            if n0 != len(domain) or any(len(m['clique']) != 1 for m in ms[:n0]):
                raise ValueError('invalid initial prefix')
            if {m['clique'][0] for m in ms[:n0]} != set(domain):
                raise ValueError('initial 1ways incomplete')
            prefix_end = n0 + len(rounds)
            with np.load(p / 'dp_measurements.npz', allow_pickle=False) as arrays:
                if set(arrays.files) != {f'y{i:04d}' for i in range(len(ms))}:
                    raise ValueError('DP measurement array keys differ')
                for i, m in enumerate(ms):
                    y = arrays[f'y{i:04d}']
                    if y.shape != (m['cells'],) or not np.isfinite(y).all():
                        raise ValueError('bad saved DP measurement')
                    if m['stddev'] <= 0:
                        raise ValueError('nonpositive noise')
            for r, m in zip(rounds, ms[n0:prefix_end]):
                if r['clique'] != m['clique'] or r['level'] != m['level'] or r['cells'] != m['cells']:
                    raise ValueError('round/measurement order mismatch')
                close(r['sigma'], m['stddev'])
                close(r['measurement_rho'], 1 / (2 * m['stddev'] ** 2))
            for t, m in zip(late, ms[prefix_end:]):
                if t['clique'] != m['clique'] or t['level'] != m['level'] or t['cells'] != m['cells']:
                    raise ValueError('late suffix mismatch')
                close(t['sigma'], m['stddev'])
            rho0 = sum(1 / (2 * m['stddev'] ** 2) for m in ms[:n0])
            rho_measure = sum(1 / (2 * m['stddev'] ** 2) for m in ms[n0:prefix_end])
            rho_select = sum(r['selection_rho'] for r in rounds)
            rho_late = sum(1 / (2 * m['stddev'] ** 2) for m in ms[prefix_end:])
            close(rho0, acc['phase_rho']['initial_1way'])
            close(rho_select + rho_measure, acc['phase_rho']['aim'])
            close(rho_late, acc['phase_rho'].get('late_pairs', 0))
            close(rho0 + rho_measure + rho_select + rho_late + acc['rho_tree'], acc['rho_used'])
            close(acc['rho_tree'], .1 * cfg['rho_total'])
            close(acc['audit']['rho_reserve'], .045 * cfg['rho_total'])
            if rho0 + rho_measure + rho_select > .855 * cfg['rho_total'] + 1e-11:
                raise ValueError('main prefix exceeds budget')
            if not acc['passed'] or not acc['formal_dp'] or acc['epsilon_upper_bound'] > 1 + 1e-9:
                raise ValueError('parent certificate failed')
            rows.append(dict(dataset=ds, rep=rep, passed=True, initial_measurements=n0,
                             round_measurements=len(rounds), late_suffix_measurements=len(late),
                             prefix_end_exclusive=prefix_end, prefix_rho_with_tree=rho0 + rho_measure + rho_select + acc['rho_tree'],
                             late_reserve=acc['audit']['rho_reserve']))
    R.write(R.OUT / 'parent_audit/report.json', dict(passed=True, checked_kst=R.now(), parents_checked=len(rows),
          frozen_python_sources_verified=checked_source, runs=rows, source_hashes=hashes,
          private_records_read=False, existing_dp_measurements_inspected=True, new_private_queries=0,
          model_reconstruction_verified=False, replay_control_verified=False,
          conclusion='35 saved DP prefixes can be separated structurally and their costs recomputed; exact fit/sampling reconstruction remains a required gate.'))
    print('PASS: 35/35 saved DP prefix structures and accounting; model reconstruction still pending')


if __name__ == '__main__':
    run()
