"""Isolated PrivPGD warm-start experiment: frozen data and native PE settings."""
import copy
import os
import secrets
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from exp022_common import ROOT, DATA, read_json, save_json, sha, now
from exp033_common import gpu_state

RESULT=ROOT/'results/exp037_privpgd_tabpe_warmstart'
CONFIG=RESULT/'protocol.json'
STATE=RESULT/'supervisor_status.json'
MANIFEST=RESULT/'source_manifest.json'
PROGRESS=ROOT/'김영석/진행현황/PrivPGD_TabPE_아이디어4_진행현황.md'
DOC=ROOT/'experiments/EXP-037_privpgd_tabpe_warmstart.md'
PYTHON=ROOT/'.runtime/envs/privpgd/bin/python'
DATASETS=['adult','default_credit']
LABELS={'adult':'Adult','default_credit':'Default Credit'}
METHODS={'privpgd_only':'PrivPGD 단독','hybrid10':'PrivPGD 10% + Tab-PE',
         'hybrid20':'PrivPGD 20% + Tab-PE','hybrid30':'PrivPGD 30% + Tab-PE'}
RATIOS={'privpgd_only':1.,'hybrid10':.1,'hybrid20':.2,'hybrid30':.3}

def kst():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')

def protected_rng():
    import numpy as np
    # Seeds are intentionally ephemeral: never logged or persisted.
    return np.random.default_rng(secrets.randbits(256))

def budgets(method,cfg):
    epsilon,delta=float(cfg['total_epsilon']),float(cfg['delta']);r=RATIOS[method]
    if method=='privpgd_only':
        return dict(epsilon_init=epsilon,delta_init=delta,epsilon_count=0.,delta_count=0.,epsilon_evolution=0.,delta_evolution=0.)
    b=dict(epsilon_init=r*epsilon,delta_init=r*delta,epsilon_count=.02*epsilon,
           delta_count=.1*delta,epsilon_evolution=(.98-r)*epsilon,delta_evolution=(.9-r)*delta)
    assert abs(sum(v for k,v in b.items() if k.startswith('epsilon_'))-epsilon)<1e-12
    assert abs(sum(v for k,v in b.items() if k.startswith('delta_'))-delta)<1e-15
    return b

def config(dataset,public_root=None):
    cfg=copy.deepcopy(read_json(CONFIG));cfg['dataset']=dataset
    cfg['tabpe']['iterations']=cfg['iterations_per_dataset'][dataset]
    folder=DATA/dataset
    if public_root:
        root=Path(public_root).resolve()
        assert root==RESULT/'preflight/public_inputs'
        folder=root/dataset
        assert read_json(folder/'provenance.json')['private_data_used'] is False
        cfg['synthetic_n'][dataset]=64
        cfg['privpgd'].update(iters=2,iters_proj=2,num_projections_proj=5,n_particles=128)
        cfg['tabpe']['iterations']=3;cfg['checkpoints'][dataset]=[0,1,3]
        cfg['wd'].update(sample_n=32,views_per_order=2)
        cfg['public_input_only']=True
    return cfg,folder

def environment(gpu=None):
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),OMP_NUM_THREADS='4',
        OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',
        PYTHONUNBUFFERED='1',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',
        MPLCONFIGDIR=str(RESULT/'runtime_cache/matplotlib'),CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return env

def verify_sources(include_data=True):
    manifest=read_json(MANIFEST)
    paths=[(p,h) for p,h in manifest['sha256'].items() if include_data or not Path(p).is_relative_to(DATA)]
    changed=[p for p,h in paths if not Path(p).exists() or sha(p)!=h]
    if changed:raise RuntimeError('Frozen source changed: '+', '.join(changed))
    return manifest

def guard_private_files():
    import sys
    blocked=[ROOT/'data/raw',ROOT/'data/processed']
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if any(path.is_relative_to(root) for root in blocked):
                raise PermissionError('DP-only reconstruction attempted private file access')
    sys.addaudithook(guard)

def atomic_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(text);os.replace(temp,path)
