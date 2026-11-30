"""EXP122 paths, immutable manifests and single-GPU admission; no scientific imports."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'results/exp122_adult_relation_precision'
PROTOCOL = RESULT/'protocol.json'
FREEZE = RESULT/'freeze_record.json'
STATE = RESULT/'supervisor_status.json'
DOC = ROOT/'experiments/EXP-122_adult_relation_precision.md'
PROGRESS = ROOT/'김영석/진행현황/EXP122_Adult_관계측정정밀도.md'
BASE = ROOT/'data/processed/exp060_signedlog_bins/adult'
RAW = ROOT/'data/processed/exp022_dp_benchmark/adult'
ARMS = ('C0_STD','C0_BAL','C0_CAP','ATOM_STD','ATOM_BAL','ATOM_CAP')
COLS = ('capital-gain', 'capital-loss')
RELATIONS = [('capital-gain','income'),('capital-loss','income'),('age','income'),('hours-per-week','income')]
AIM_PY = ROOT/'.runtime/envs/aim/bin/python'
TREE_PY = ROOT/'.runtime/envs/dpmm/bin/python'
EVAL_PY = ROOT/'.runtime/envs/privpgd/bin/python'
GPU_UUID = 'GPU-43789010-57f7-c4ee-6659-47b15a23366c'

def now(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp')
    q.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=float)+'\n');q.replace(p)
def atomic_text(p,t):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(t);q.replace(p)
def run_dir(arm,rep): return RESULT/'runs'/arm/f'rep{rep}'
def input_dir(arm,rep): return RESULT/'restricted_preprocess'/arm/f'rep{rep}'
def eval_dir(arm,rep): return RESULT/'evaluation'/arm/f'rep{rep}'
def eps_aim(arm): return .9 if arm.startswith('ATOM_') else 1.
def eps_tree(arm): return .1 if arm.startswith('ATOM_') else 0.
def jobs(): return [(ARMS[(i+r)%6],r) for r in range(10) for i in range(6)]

def environment(gpu=False):
    env=dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=GPU_UUID if gpu else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',
        PYTHONPATH=os.pathsep.join(map(str,[ROOT/'scripts',ROOT/'baseline',ROOT/'.runtime/exp034_deps',ROOT/'third_party/aim-reference-exp022/mechanisms'])),
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',
        TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',
        XLA_PYTHON_CLIENT_MEM_FRACTION='0.75',JAX_ENABLE_COMPILATION_CACHE='false',
        MPLCONFIGDIR=str(RESULT/'runtime_cache/matplotlib'))
    if gpu: env.pop('JAX_PLATFORMS',None);env.pop('XLA_FLAGS',None)
    else: env['JAX_PLATFORMS']='cpu'
    return env

def verify(generation=False):
    f=read(FREEZE);assert sha(PROTOCOL)==f['protocol_sha256'],'EXP122 protocol changed'
    for p,h in f['generation_sha256' if generation else 'sha256'].items():
        assert sha(ROOT/p)==h,'Frozen dependency changed: '+p
    return read(PROTOCOL)

def ram_mib():
    cg=Path('/sys/fs/cgroup');limit=(cg/'memory.max').read_text().strip()
    host=next(int(l.split()[1])//1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    return host if limit=='max' else min(host,(int(limit)-int((cg/'memory.current').read_text()))//1048576)

def gpu_snapshot():
    raw=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20).strip().split(', ')
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=20)
    processes=[]
    for line in clients.splitlines():
        a=[s.strip() for s in line.split(',')]
        if len(a)==3 and a[0]==raw[0]:processes.append(dict(pid=int(a[1]),memory_mib=a[2]))
    return dict(uuid=raw[0],total_mib=int(raw[1]),used_mib=int(raw[2]),utilization=int(raw[3]),processes=processes,checked_kst=now())

def project_gpu_jobs(exclude=()):
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) in exclude:continue
        try:
            argv=[x.decode(errors='replace') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if not argv or 'python' not in Path(argv[0]).name:continue
            scripts=[x for x in argv[1:] if x.endswith('.py')]
            if not ((p/'cwd').resolve()==ROOT or any(str(ROOT) in x for x in scripts)):continue
            e=dict(x.split(b'=',1) for x in (p/'environ').read_bytes().split(b'\0') if b'=' in x)
            visible=e.get(b'CUDA_VISIBLE_DEVICES',b'')
            if visible not in (b'',b'-1') and e.get(b'JAX_PLATFORMS')!=b'cpu':
                found.append(dict(pid=int(p.name),script=Path(scripts[0]).name if scripts else 'python',gpu=visible.decode()))
        except (OSError,PermissionError,ValueError):pass
    return found

def idle():
    g=gpu_snapshot()
    return not g['processes'] and g['used_mib']<=32 and g['utilization']==0 and not project_gpu_jobs(exclude=(os.getpid(),))

def progress(state):
    state['updated_kst']=now();save(STATE,state)
    j=state.get('jobs',[]);done=sum(x.get('generation')=='passed' for x in j);ev=sum(x.get('evaluation')=='passed' for x in j)
    lines=['# EXP-122 · Adult 자본 관계 측정 정밀도','',f"갱신: {now()} · {state['stage']} · 생성{done}/60 · 평가{ev}/60",'',
        '사용자 실행 승인: 물리 GPU2만 사용 · 사용자 실험 전체 동시 GPU 최대1개 · 생성 순차 · private 실패 자동 재시도 없음.',
        '6조건×독립10회. 모든 출력 동결 후 CPU 평가. 결과표 자동 반영 없음.','',
        '| 조건 | 반복 | 전처리 | 생성 | 평가 | 진행 |','|---|---:|---|---|---|---|']
    for x in j:
        detail=x.get('detail','');p=run_dir(x['arm'],x['rep'])/'generation_progress.json'
        if x.get('generation')=='running' and p.exists():
            v=read(p);detail=f"측정{v['round']}회 · ρ {100*v['rho_used']/v['rho_budget']:.1f}%"
        lines.append(f"| {x['arm']} | {x['rep']} | {x.get('preprocess','pending')} | {x.get('generation','pending')} | {x.get('evaluation','pending')} | {detail} |")
    lines+=['',f'[실험 설계]({DOC}) · [상태 JSON]({STATE})','']
    atomic_text(PROGRESS,'\n'.join(lines))
    a,b='<!-- AUTO_STATUS_BEGIN -->','<!-- AUTO_STATUS_END -->'
    old=DOC.read_text()
    if a in old:atomic_text(DOC,old.split(a)[0]+a+f"\n{now()} · {state['stage']} · 생성{done}/60 · 평가{ev}/60\n"+b+old.split(b,1)[1])
