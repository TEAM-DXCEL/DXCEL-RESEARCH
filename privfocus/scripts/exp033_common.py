"""Paths and frozen configuration for the one-shot DP sketch pilot."""
import os
import subprocess
import csv
from pathlib import Path
from exp022_common import ROOT, DATA, read_json, save_json, sha, now

RESULT = ROOT / 'results/exp033_one_shot_dp_sketch'
CONFIG = RESULT / 'protocol.json'
STATE = RESULT / 'supervisor_status.json'
MANIFEST = RESULT / 'source_manifest.json'
PYTHON = ROOT / '.runtime/envs/privpgd/bin/python'
PROGRESS = ROOT / '김영석/진행현황/DP_Sketch_아이디어1_진행현황.md'
DOC = ROOT / 'experiments/EXP-033_one_shot_dp_sketch.md'
METHODS = {
    'A_rff': 'A · 원본 RFF',
    'B_random_encoder': 'B · 무학습 encoder + RFF',
    'C_pretrained': 'C · 사전학습 encoder + RFF',
    'D_low_joint': 'D · C + Low-order',
    'E_full': 'E · D + Conditional',
}
DATASETS = ['adult', 'default_credit']
LABELS = {'adult': 'Adult', 'default_credit': 'Default Credit'}


def allocation(method, cfg):
    fractions = cfg['sketch_fractions'][method]
    blocks = {k: dict(epsilon=(1-cfg['count_epsilon_fraction'])*cfg['total_epsilon']*v,
                      delta=cfg['delta']*v)
              for k, v in fractions.items() if v > 0}
    eps_count = cfg['count_epsilon_fraction']*cfg['total_epsilon']
    assert abs(eps_count+sum(b['epsilon'] for b in blocks.values())-cfg['total_epsilon']) < 1e-12
    assert abs(sum(b['delta'] for b in blocks.values())-cfg['delta']) < 1e-15
    return blocks, eps_count


def environment(gpu=None):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
               NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1', PYTHONNOUSERSITE='1',
               PYTHONHASHSEED='0', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return env


def gpu_state(gpu=2):
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True)
    row = next(r for r in csv.reader(output.splitlines()) if int(r[0]) == gpu)
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    pids = [r[1].strip() for r in csv.reader(apps.splitlines())
            if len(r) >= 2 and r[0].strip() == row[1].strip()]
    return dict(index=gpu, memory_mib=int(row[2]), utilization=int(row[3]), pids=pids,
                idle=not pids and int(row[2]) <= 64 and int(row[3]) == 0)


def verify_sources(include_data=True):
    manifest = read_json(MANIFEST)
    paths = [(p, h) for p, h in manifest['sha256'].items()
             if include_data or not Path(p).is_relative_to(DATA)]
    changed = [p for p, h in paths if not Path(p).exists() or sha(p) != h]
    if changed:
        raise RuntimeError('Frozen source changed: '+', '.join(changed))
    return manifest

