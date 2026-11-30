"""Isolated DP-MAR measurement-replay pilot; no changes to earlier experiments."""
import math
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from exp022_common import ROOT, DATA, read_json, save_json, sha, now
from exp033_common import gpu_state

RESULT = ROOT/'results/exp034_dp_mar_replay'
CONFIG = RESULT/'protocol.json'
STATE = RESULT/'supervisor_status.json'
MANIFEST = RESULT/'source_manifest.json'
PROGRESS = ROOT/'김영석/진행현황/DP_MAR_아이디어3_진행현황.md'
DOC = ROOT/'experiments/EXP-034_dp_mar_replay.md'
PYTHON = ROOT/'.runtime/envs/privpgd/bin/python'
AIM_PYTHON = ROOT/'.runtime/envs/aim/bin/python'
DEPS = ROOT/'.runtime/exp034_deps'
DATASETS = ['adult','default_credit']
LABELS = {'adult':'Adult','default_credit':'Default Credit'}
METHODS = {'anchor_only':'초기 Anchor (저예산 대조군)',
 'A_current':'A · 현재 측정 / 제약 없음',
 'B_cumulative':'B · 누적 측정 / 제약 없음',
 'C_current_anchor':'C · 현재 측정 / Anchor 제약',
 'D_cumulative_anchor':'D · 누적 측정 / Anchor 제약'}

def kst(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')

def rho_budget(epsilon,delta):
    return (math.sqrt(math.log(1/delta)+epsilon)-math.sqrt(math.log(1/delta)))**2

def epsilon_bound(rho,delta):
    return rho+2*math.sqrt(rho*math.log(1/delta))

def environment(gpu=None):
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
       OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',
       PYTHONUNBUFFERED='1',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',
       XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.65',
       JAX_ENABLE_X64='true',JAX_ENABLE_COMPILATION_CACHE='false',
       MPLCONFIGDIR=str(RESULT/'runtime_cache/matplotlib'),
       CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return env

def verify_sources(include_data=True):
    manifest=read_json(MANIFEST)
    items=[(p,h) for p,h in manifest['sha256'].items()
           if include_data or not Path(p).is_relative_to(DATA)]
    changed=[p for p,h in items if not Path(p).exists() or sha(p)!=h]
    if changed: raise RuntimeError('Frozen inputs changed: '+', '.join(changed))

def guard_private_files():
    import sys
    blocked=[ROOT/'data/raw',ROOT/'data/processed']
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if any(path.is_relative_to(root) for root in blocked):
                raise PermissionError('Post-processing attempted private-data file access')
    sys.addaudithook(guard)

def atomic_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(text);os.replace(temp,path)
