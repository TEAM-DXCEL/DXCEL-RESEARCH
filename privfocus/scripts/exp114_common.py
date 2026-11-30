"""Isolated five-dataset baseline/C0 campaign; existing frozen files are read-only."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results/exp114_five_dataset_benchmark'
DATA = ROOT / 'data/processed/exp114_five_dataset_benchmark'
PROTOCOL = RESULT / 'protocol.json'
STATE = RESULT / 'supervisor_status.json'
MANIFEST = RESULT / 'freeze.json'
PROGRESS = ROOT / '김영석/진행현황/EXP114_추가5개데이터_진행현황.md'
DOC = ROOT / 'experiments/EXP-114_five_dataset_benchmark.md'
REPORT = ROOT / '김영석/결과표'
DATASETS = ['bank_marketing', 'shoppers', 'magic', 'acs_mobility_ca', 'california_housing']
MODELS = ['tabpe', 'aim', 'privpgd', 'c0', 'tabdiff']
LABELS = dict(bank_marketing='Bank', shoppers='Shoppers', magic='MAGIC', acs_mobility_ca='ACS_Mobility', california_housing='California_Housing',
              tabpe='Tab-PE', aim='AIM', privpgd='PrivPGD', c0='C0', tabdiff='TabDiff (비-DP)')
SYNTHETIC_N = dict(bank_marketing=36000, shoppers=10000, magic=15000, acs_mobility_ca=64000, california_housing=16000)


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=float) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def run_dir(dataset, model, seed):
    return RESULT / 'runs' / dataset / model / f'seed{seed}'


def python_for(model):
    if model in ('aim', 'c0'):
        return ROOT / '.runtime/envs/aim/bin/python'
    if model == 'tabdiff':
        return Path('/home/youngseok3/.conda/envs/tabdiff/bin/python')
    return ROOT / '.runtime/envs/privpgd/bin/python'


def environment(model, public=False, gpu=True):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES='2' if gpu else '', PYTHONUNBUFFERED='1',
               PYTHONPATH=os.pathsep.join([str(ROOT/'scripts'), str(ROOT/'baseline'), str(ROOT/'.runtime/exp034_deps')]),
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2',
               WANDB_MODE='disabled', XLA_PYTHON_CLIENT_PREALLOCATE='false',
               XLA_PYTHON_CLIENT_MEM_FRACTION='0.35', MPLCONFIGDIR=str(RESULT/'runtime_cache/matplotlib'),
               CUBLAS_WORKSPACE_CONFIG=':4096:8')
    # AIM's existing baseline recipe is CPU. C0 uses the same resource-only cache cleanup.
    if model in ('aim', 'c0'):
        env.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_COMPILATION_CACHE='false',
                   XLA_FLAGS='--xla_cpu_parallel_codegen_split_count=1')
    else:
        env.pop('JAX_PLATFORMS', None)
    if model != 'tabdiff':
        env['PYTHONNOUSERSITE'] = '1'
    return env


def verify(generation=False):
    record = read(MANIFEST)
    assert sha(PROTOCOL) == record['protocol_sha256'], 'Protocol changed'
    for p, h in record['generation_sha256' if generation else 'sha256'].items():
        if sha(ROOT / p) != h:
            raise RuntimeError('Frozen file changed: ' + p)
    return record


def gpu_snapshot():
    def q(kind, fields):
        r = subprocess.run(['nvidia-smi', '--query-'+kind+'='+fields, '--format=csv,noheader,nounits'],
                           text=True, capture_output=True, check=True, timeout=20)
        return [[x.strip() for x in line.split(',')] for line in r.stdout.strip().splitlines() if line]
    devices=q('gpu','index,uuid,memory.total,memory.used,utilization.gpu')
    procs=q('compute-apps','gpu_uuid,pid,used_memory')
    device=next(r for r in devices if r[0]=='2')
    return dict(checked_kst=now(), gpu=2, uuid=device[1], total_mib=int(device[2]), used_mib=int(device[3]),
                utilization=int(device[4]), processes=[r for r in procs if r[0]==device[1]])


def ram_available():
    cg=Path('/sys/fs/cgroup')
    limit=(cg/'memory.max').read_text().strip()
    used=int((cg/'memory.current').read_text())
    if limit=='max':
        info={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()}
        return info['MemAvailable']
    return int(limit)-used


def progress(state):
    state['updated_kst']=now()
    save(STATE,state)
    jobs=state['jobs']; done=sum(j['status']=='passed' for j in jobs)
    ev=sum(j.get('evaluation')=='passed' for j in jobs)
    text=['# EXP114 · 추가 5개 데이터셋 · 4 baseline + C0', '',
          f"갱신: {now()} · 생성 {done}/75 · 평가 {ev}/75 · {state.get('stage','준비')}", '',
          '물리 GPU2만 사용 · GPU 여유/RAM을 확인해 병행 배치 · 기존 학습 유지 · private 실패 자동 재시도 없음.', '',
          '| 데이터 | 방법 | 반복 | 생성 | 평가 | 진행 |', '|---|---|---:|---|---|---|']
    for j in jobs:
        detail=j.get('detail','')
        folder=run_dir(j['dataset'],j['model'],j['seed'])
        if j['status']=='running':
            for fname in ('training_progress.json','generation_progress.json','progress.json'):
                p=folder/fname
                if p.exists():
                    try:
                        v=read(p)
                        if 'epoch' in v: detail=f"epoch {v['epoch']}/{v['epochs']}"
                        elif 'round' in v: detail=f"측정 {v['round']}회 · 예산 {100*v['rho_used']/v['rho_budget']:.1f}%"
                        elif 'iteration' in v: detail=f"PE iteration {v['iteration']}"
                        break
                    except (ValueError,KeyError): pass
        text.append(f"| {LABELS[j['dataset']]} | {LABELS[j['model']]} | {j['seed']} | {j['status']} | {j.get('evaluation','pending')} | {detail} |")
    text += ['', f'[실험 기록]({DOC}) · [상태 JSON]({STATE}) · [결과표]({REPORT})', '']
    temp=PROGRESS.with_suffix('.tmp');temp.write_text('\n'.join(text));temp.replace(PROGRESS)


def guard_generation(public=False):
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        p=Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(ROOT/'data/raw') or (p.is_relative_to(ROOT/'data/processed') and
                (public or p.name in ('holdout.csv','test.csv','holdout_discrete.csv','test_discrete.csv'))):
            raise PermissionError('Generation cannot read raw/evaluation inputs: '+str(p))
    sys.addaudithook(hook)


def audit_output(folder,model,log,public=False):
    """Independent bookkeeping over completed artifacts, including reference AIM's printed rho ledger."""
    folder=Path(folder);meta=read(folder/'run_metadata.json');acc=read(folder/'accounting.json')
    assert meta['status']=='passed' and read(folder/'integrity.json')['passed']
    assert sha(folder/'synthetic.csv')==meta['synthetic_sha256']
    assert sha(folder/'accounting.json')==meta['accounting_sha256']
    audit=dict(status='passed',model=model,checked_kst=now(),public_fixture=public,output_sha256_checked=True,
               raw_rng_seed_saved=False,formal_dp=model!='tabdiff')
    if model=='aim':
        ledger=[(float(a),float(b)) for a,b in re.findall(r'Budget Used ([0-9.eE+-]+) / ([0-9.eE+-]+)',Path(log).read_text(errors='replace'))]
        assert ledger and all(a<=b*(1+1e-10) for a,b in ledger)
        assert all(abs(b-acc['rho_budget'])<1e-12 for a,b in ledger)
        assert abs(ledger[-1][0]-acc['rho_budget'])<1e-10
        calls=acc['dp_rng_calls'];assert calls['choice']==len(ledger)
        assert calls['normal']==len(ledger)+read(folder/'integrity.json')['columns']
        audit.update(rounds=len(ledger),rho_used=ledger[-1][0],rho_budget=acc['rho_budget'],dp_rng_calls=calls)
    elif model=='c0':
        assert acc['rho_used']<=acc['rho_budget']*(1+1e-10)
        assert acc['dp_rng_calls']['choice']==acc['rounds']
        assert acc['dp_rng_calls']['normal']==len(acc['initial_cliques'])+acc['rounds']
        audit.update(rho_used=acc['rho_used'],rho_budget=acc['rho_budget'],rounds=acc['rounds'])
    elif model=='tabpe':
        assert acc['epsilon_composition']<=acc['epsilon_total']+1e-6
        assert acc['delta_composition']<=acc['delta_total']*(1+1e-9)
        assert acc['dp_rng_calls']['normal']==acc['expected_normal_calls']
        audit.update(epsilon_composition=acc['epsilon_composition'],delta_composition=acc['delta_composition'],noise_calls=acc['dp_rng_calls'])
    elif model=='privpgd':
        assert acc['independent_gaussian_delta_at_epsilon']<=acc['delta_total']*(1+1e-6)
        assert acc['private_noise_seed_saved'] is False and acc['private_train_total_passed_to_engine'] is False
        assert acc['native_particle_rows']>=meta['output_n'] or public
        audit.update(analytic_delta=acc['independent_gaussian_delta_at_epsilon'],sigma=acc['noise_sigma'])
    else:
        assert acc['formal_dp'] is False and acc['epsilon_total'] is None
        train=read(folder/'training_status.json')
        assert train['completed_epochs']==(2 if public else 8000)
        audit.update(completed_epochs=train['completed_epochs'],checkpoint_sha256=acc['checkpoint_sha256'])
    return audit
