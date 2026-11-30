"""EXP-149: AIM + PrivTree baseline (benchmark setting) on the seven datasets, CPU only.

Pipeline per DP run (dataset, rep):
  1. release  (dpmm env)  PrivTree edges for every equal-width 'bin' column of the existing AIM baseline input,
                          rho_tree = 10% of rho split equally over those k columns; each column pure eps_c-DP with
                          eps_c = sqrt(2 rho_tree / k) (eps-DP => eps^2/2-zCDP, Bun-Steinke Prop. 1.4); public theta.
  2. generate (aim env)   re-encode Train with the released edges, run the UNCHANGED reference AIM.run with rho = 90%,
                          decode the DP synthetic cells two ways (post-processing of one DP output):
                          PT_UNIF uniform inside the bin (benchmark default), PT_MID bin midpoint (as the AIM column).
Budget sources: Ganev et al. CCS 2025 (arXiv 2504.06923 Sec. 3.5) and Chen et al. 2025 (arXiv 2504.14061 App. D.3).
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results/exp149_aim_privtree_baseline'
PROTOCOL = RESULT / 'protocol.json'
FREEZE = RESULT / 'freeze_record.json'
STATE = RESULT / 'supervisor_status.json'
AUTH = RESULT / 'authorization_private.json'
DOC = ROOT / 'experiments/EXP-149_aim_privtree_baseline.md'
PROGRESS = ROOT / '김영석/진행현황/EXP149_AIM_PrivTree_baseline.md'
AIM_PY = ROOT / '.runtime/envs/aim/bin/python'
DPMM_PY = ROOT / '.runtime/envs/dpmm/bin/python'
EVAL_PY = ROOT / '.runtime/envs/privpgd/bin/python'
BINDINGS = ROOT / 'results/exp139_atom_coverage_defer/protocol.json'  # existing AIM baseline inputs, N, common N
DATASETS = ('acs_mobility_ca', 'default_credit', 'bank_marketing', 'adult', 'shoppers', 'magic', 'california_housing')  # longest first
ARMS = ('PT_UNIF', 'PT_MID')
LABELS = dict(PT_UNIF='AIM + PrivTree (benchmark setting, uniform decoding)', PT_MID='AIM + PrivTree (bin-midpoint decoding)')
TREE_FRACTION = .1
MAX_BINS = 32
# public_n = split fraction 0.8 x public dataset size (EXP-022 protocol / UCI / sklearn / folktables source file); never from Train
PUBLIC_SIZE = dict(adult=48842, default_credit=30000, bank_marketing=45211, shoppers=12330, magic=19020,
                   california_housing=20640, acs_mobility_ca=80329)
SPLIT_FRACTION = .8
SEED_BASE = 1490000  # public decoding RNG only
CORES = list(range(48, 60))
WORKERS = 3


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(p):
    return json.loads(Path(p).read_text())


def save(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f'.{os.getpid()}.tmp'); t.write_text(json.dumps(v, ensure_ascii=False, indent=1, default=float) + '\n'); t.replace(p)


def atomic_text(p, text):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f'.{os.getpid()}.tmp'); t.write_text(text); t.replace(p)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def binding(ds):
    return read(BINDINGS)['bindings'][ds]


def folder(ds):
    return Path(binding(ds)['baseline_input'])


def public_n(ds):
    return SPLIT_FRACTION * PUBLIC_SIZE[ds]


def run_dir(ds, arm, rep, base=None):
    return (base or RESULT / 'runs') / ds / arm / f'rep{rep}'


def eval_dir(ds, arm, rep):
    return RESULT / 'evaluation' / ds / arm / f'rep{rep}'


def release_dir(ds, rep, base=None):
    return (base or RESULT / 'releases') / ds / f'rep{rep}'


def jobs():
    return [(ds, r) for ds in DATASETS for r in range(5)]


def cores(slot):
    return CORES[4 * slot:4 * slot + 4]


def env(slot=0, evaluate=False):
    e = dict(os.environ)
    e.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0',
             PYTHONNOUSERSITE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2',
             XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_ENABLE_COMPILATION_CACHE='false', WANDB_MODE='disabled',
             PYTHONPATH=os.pathsep.join(map(str, [ROOT / 'scripts', ROOT / 'baseline', ROOT / '.runtime/exp034_deps',
                                                  ROOT / 'third_party/aim-reference-exp022/mechanisms',
                                                  ROOT / '진원규/EXP-103_v3_reevaluation/scripts'])),
             MPLCONFIGDIR=str(RESULT / 'runtime_cache' / f'matplotlib{slot}'), EXP149_SLOT=str(slot))
    return e


def verify(evaluation=False):
    f = read(FREEZE)
    assert sha(PROTOCOL) == f['protocol_sha256'], 'EXP-149 protocol changed after freeze'
    for p, h in f['sha256' if evaluation else 'generation_sha256'].items():
        assert sha(ROOT / p) == h, 'Frozen file changed: ' + p
    return read(PROTOCOL)
