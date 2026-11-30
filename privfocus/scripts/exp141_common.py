"""EXP-141: late guarantee of public-documentation relations on SL-AIM (7 datasets). CPU only.

One generation = one DP run of exp141_mechanism.LateGuaranteeAIM (EXP-124 BASE loop with a 5%-of-rho reserve counted
as used) that yields two public outputs from the same DP transcript: AIM95 (the AIM model before the late step,
post-processing only) and LATE (documentation pairs never selected by this run's AIM, measured with the reserve, refit).
Documentation pairs: EXP-138 lists (6 datasets) and the EXP-124 Default manual 11 pairs.
Controls reused unchanged: EXP-124 BASE/AUTO, EXP-138 MANUAL_DOC, EXP-124 Default MANUAL.
"""
import os
from pathlib import Path
import exp124_common as E124
from exp124_common import now, read, save, sha, atomic_text, source, raw

ROOT = E124.ROOT
RESULT = ROOT / 'results/exp141_late_relation_guarantee'
PROTOCOL = RESULT / 'protocol.json'
FREEZE = RESULT / 'freeze_record.json'
STATE = RESULT / 'supervisor_status.json'
DOC = ROOT / 'experiments/EXP-141_late_relation_guarantee.md'
PROGRESS = ROOT / '김영석/진행현황/EXP141_문서관계_늦은보장.md'
AIM_PY, EVAL_PY = E124.AIM_PY, E124.EVAL_PY
REFERENCE = ROOT / 'results/exp124_slaim_auto_relations'
EXP138 = ROOT / 'results/exp138_slaim_manual_public_relations'
# Longest generation first (EXP-124/131/133 timings) so the three workers stay balanced.
DATASETS = ('acs_mobility_ca', 'default_credit', 'bank_marketing', 'shoppers', 'adult', 'magic', 'california_housing')
ARMS = ('LATE', 'AIM95')  # both outputs of the same generation
LABELS = dict(BASE='SL-AIM', AUTO='SL-AIM+AutoRel', MANUAL='SL-AIM+Manual', MANUAL_DOC='SL-AIM+ManualDoc',
              LATE='SL-AIM+LateDoc', AIM95='SL-AIM-95 (before late step)')
RESERVE = .05  # fraction of the internal zCDP rho (not of epsilon)
CORES = list(range(52, 64))
WORKERS = 3
SEED_BASE = 1410000  # public sampling RNG of the final synthetic draw only; DP noise is SecretRNG (OS entropy)


def doc_pairs(ds):
    """Documentation pairs in EXP-124 workload column order: EXP-138 lists, Default = EXP-124 manual 11 pairs."""
    if ds == 'default_credit':
        return [tuple(p) for p in read(REFERENCE / 'protocol.json')['manual_pairs']]
    from exp138_lists import canonical
    return canonical(ds)[0]


def root(arm):
    return RESULT if arm in ARMS else EXP138 if arm == 'MANUAL_DOC' else REFERENCE


def run_dir(ds, arm, rep):
    return root(arm) / 'runs' / ds / arm / f'rep{rep}'


def eval_dir(ds, arm, rep):
    return root(arm) / 'evaluation' / ds / arm / f'rep{rep}'


def restricted_dir(ds, arm, rep):
    return root(arm) / 'restricted_diagnostics' / ds / arm / f'rep{rep}'


def manual_arm(ds):
    return 'MANUAL' if ds == 'default_credit' else 'MANUAL_DOC'


REPS = range(6)  # 0-4 planned; 5 = user-approved replacement of a failed private run (excluded_failed_runs.json)


def replacements():
    """(dataset, rep) replacement runs approved by the user for failed private runs; the failed run is never retried."""
    p = RESULT / 'excluded_failed_runs.json'
    return [(v['dataset'], v['replacement_rep']) for v in read(p)['runs'] if v.get('replacement_rep') is not None] if p.exists() else []


def jobs():
    """35 planned independent DP runs (SecretRNG) + approved replacements, each producing LATE and AIM95;
    dataset blocks longest first, a replacement right after its dataset block."""
    rep = replacements()
    return [j for ds in DATASETS for j in [(ds, r) for r in range(5)] + [x for x in rep if x[0] == ds]]


def cores(slot):
    return CORES[4 * slot:4 * slot + 4]


def env(slot=0):
    e = E124.environment(False, slot)
    e['MPLCONFIGDIR'] = str(RESULT / 'runtime_cache' / f'matplotlib{slot}')
    e.pop('EXP124_SLOT', None); e['EXP141_SLOT'] = str(slot)
    return e


def verify(evaluation=False):
    """EXP-141 frozen files unchanged (generation subset, or full set incl. Holdout/Test and reused controls)."""
    f = read(FREEZE)
    assert sha(PROTOCOL) == f['protocol_sha256'], 'EXP-141 protocol changed after freeze'
    for p, h in f['sha256' if evaluation else 'generation_sha256'].items():
        assert sha(ROOT / p) == h, 'Frozen file changed: ' + p
    return read(PROTOCOL)
