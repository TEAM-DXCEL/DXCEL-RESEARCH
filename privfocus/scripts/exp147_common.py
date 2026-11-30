"""EXP-147: C0 (SL-AIM, EXP-124 input) + COVERAGE_DEFER relation control + late documentation pairs (7 datasets, CPU).

One generation = one DP run of exp147_mechanism.CoverageLateAIM (the EXP-141 loop with the EXP-139 coverage bonus and
coverage-deferred annealing) giving two outputs from the same DP transcript:
  COV95    AIM model before the late step (post-processing only)             <- compare with EXP-141 AIM95: coverage effect
  COVLATE  + documentation pairs never selected by this run's AIM (5% reserve) <- compare with COV95 (paired), EXP-141 LATE
Controls reused unchanged: EXP-141 AIM95/LATE, EXP-124 BASE.
Folder names reuse the EXP-141 layout (runs/<ds>/<arm>/rep<r>) so the frozen EXP-124 evaluator can be rebound.
"""
from pathlib import Path
import exp124_common as E124
import exp141_common as C141
from exp124_common import now, read, save, sha, atomic_text, source, raw

ROOT = E124.ROOT
RESULT = ROOT / 'results/exp147_c0_coverage_defer_late'
PROTOCOL = RESULT / 'protocol.json'
FREEZE = RESULT / 'freeze_record.json'
STATE = RESULT / 'supervisor_status.json'
AUTH = RESULT / 'authorization_private.json'
DOC = ROOT / 'experiments/EXP-147_c0_coverage_defer_late.md'
PROGRESS = ROOT / '김영석/진행현황/EXP147_C0_COVERAGE_DEFER_LATE.md'
AIM_PY, EVAL_PY = E124.AIM_PY, E124.EVAL_PY
EXP141 = C141.RESULT
REFERENCE = C141.REFERENCE  # EXP-124
DATASETS = C141.DATASETS    # longest generation first
ARMS = ('COVLATE', 'COV95')
LABELS = dict(BASE='SL-AIM', AIM95='SL-AIM-95 (EXP-141)', LATE='SL-AIM+LateDoc (EXP-141)',
              COV95='SL-AIM-95+CoverageDefer (before late step)', COVLATE='SL-AIM+CoverageDefer+LateDoc')
RESERVE = C141.RESERVE      # 5% of internal zCDP rho, as EXP-141
COVERAGE_STRENGTH = .5      # EXP-139 / EXP-135 value
DEFER = True
SEED_BASE = 1470000         # public sampling RNG of the final draw only; DP noise = SecretRNG (OS entropy)
CORES = list(range(32, 44))
WORKERS = 3
doc_pairs = C141.doc_pairs


def run_dir(ds, arm, rep):
    if arm in ARMS: return RESULT / 'runs' / ds / arm / f'rep{rep}'
    return C141.run_dir(ds, arm, rep)


def eval_dir(ds, arm, rep):
    if arm in ARMS: return RESULT / 'evaluation' / ds / arm / f'rep{rep}'
    return C141.eval_dir(ds, arm, rep)


def restricted_dir(ds, arm, rep):
    if arm in ARMS: return RESULT / 'restricted_diagnostics' / ds / arm / f'rep{rep}'
    return C141.restricted_dir(ds, arm, rep)


def control_reps(ds, arm):
    """EXP-141 AIM95/LATE: Default uses rep1-5 (rep0 failed, rep5 approved replacement); EXP-124 BASE rep0-4."""
    if arm in ('AIM95', 'LATE') and ds == 'default_credit': return [1, 2, 3, 4, 5]
    return list(range(5))


def jobs():
    return [(ds, r) for ds in DATASETS for r in range(5)]


def cores(slot):
    return CORES[4 * slot:4 * slot + 4]


def env(slot=0):
    e = E124.environment(False, slot)
    e['MPLCONFIGDIR'] = str(RESULT / 'runtime_cache' / f'matplotlib{slot}')
    e.pop('EXP124_SLOT', None); e['EXP147_SLOT'] = str(slot)
    return e


def verify(evaluation=False):
    f = read(FREEZE)
    assert sha(PROTOCOL) == f['protocol_sha256'], 'EXP-147 protocol changed after freeze'
    for p, h in f['sha256' if evaluation else 'generation_sha256'].items():
        assert sha(ROOT / p) == h, 'Frozen file changed: ' + p
    return read(PROTOCOL)
