"""EXP-060: AIM measurement domain in signed-log bins + public atoms (instead of linear 32 bins) for idea-2 H10 and N1.

The AIM folder (train_discrete / domain / inverse) is rebuilt by a public rule: for every column with the public EXP-028
signed-log transform, the 32 cells are the public atoms (0, and -1 when in the public range) plus equal-width bins of the
signed-log (PE) public range; decoding uses the atom value or the bin midpoint in signed-log space restored to original
units. Other columns, the workload, the schema and every evaluation input are unchanged (EXP-022)."""
import fcntl
import json
import subprocess
import csv
from pathlib import Path
from exp022_common import ROOT, DATA, read_json, save_json, sha, now

RESULT = ROOT / 'results/exp060_signedlog_aim_bins'
CONFIG = RESULT / 'protocol.json'
STATE = RESULT / 'supervisor_status.json'
MANIFEST = RESULT / 'source_manifest.json'
CLAIMS = RESULT / 'gpu_claims.json'
AIM_DATA = ROOT / 'data/processed/exp060_signedlog_bins'
TRANSFORMED = ROOT / 'data/processed/exp028_signed_log'
PYTHON = ROOT / '.runtime/envs/privpgd/bin/python'
AIM_PYTHON = ROOT / '.runtime/envs/aim/bin/python'
DATASETS = ['adult', 'default_credit']
SEEDS = list(range(10))
ARMS = ['H10L', 'N1L']   # H10 / N1 on the signed-log AIM domain
METHOD = 'hybrid10'
CELLS = 32


def init_dir(dataset, seed):
    return RESULT / 'aim_init' / dataset / f'eps1_seed{seed}' / 'initialization'


def run_dir(arm, dataset, seed):
    return RESULT / 'runs' / arm / dataset / f'eps1_seed{seed}'


def verify_sources():
    manifest = read_json(MANIFEST)
    changed = [p for p, digest in manifest['sha256'].items() if not Path(p).exists() or sha(p) != digest]
    if changed:
        raise RuntimeError('Frozen inputs/scripts changed: ' + ', '.join(changed))


def free_gpus():
    """GPUs with no compute process and <= 64 MiB used (user rule: use any empty GPU when needed)."""
    rows = list(csv.reader(subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                                    '--format=csv,noheader,nounits'], text=True).splitlines()))
    busy = {line.split(',')[0].strip() for line in subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True).splitlines() if line.strip()}
    return [int(r[0]) for r in rows if r[1].strip() not in busy and int(r[2]) <= 64]


def claim_gpu(owner):
    """Atomically pick an empty GPU not claimed by another EXP-060 worker; returns index or None."""
    CLAIMS.touch(exist_ok=True)
    with open(CLAIMS, 'r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        claims = json.loads(f.read() or '{}')
        for g in free_gpus():
            if str(g) not in claims:
                claims[str(g)] = owner
                f.seek(0); f.truncate(); f.write(json.dumps(claims))
                return g
        return None


def release_gpu(gpu):
    with open(CLAIMS, 'r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        claims = json.loads(f.read() or '{}')
        claims.pop(str(gpu), None)
        f.seek(0); f.truncate(); f.write(json.dumps(claims))
