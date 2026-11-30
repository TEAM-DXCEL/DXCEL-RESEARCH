"""EXP124: isolated SL-AIM comparison, physical GPU2, no frozen file edits."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
import subprocess

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'results/exp124_slaim_auto_relations'
PROTOCOL=RESULT/'protocol.json'
FREEZE=RESULT/'freeze_record.json'
STATE=RESULT/'supervisor_status.json'
DOC=ROOT/'experiments/EXP-124_slaim_auto_relations.md'
PROGRESS=ROOT/'김영석/진행현황/EXP124_SL_AIM_자동관계_7개데이터셋.md'
DATASETS=('adult','default_credit','bank_marketing','shoppers','magic','acs_mobility_ca','california_housing')
ARMS=('BASE','RANDOM','AUTO','MANUAL')
LABELS=dict(BASE='SL-AIM',RANDOM='SL-AIM+Random',AUTO='SL-AIM+AutoRel',MANUAL='SL-AIM+Manual')
GPU_UUID='GPU-43789010-57f7-c4ee-6659-47b15a23366c'
AIM_PY=ROOT/'.runtime/envs/aim/bin/python'
EVAL_PY=ROOT/'.runtime/envs/privpgd/bin/python'

def now():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=float)+'\n');q.replace(p)
def atomic_text(p,t):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(t);q.replace(p)
def source(ds):return ROOT/'data/processed/exp060_signedlog_bins'/ds if ds in DATASETS[:2] else ROOT/'data/processed/exp114_five_dataset_benchmark'/(ds+'_c0')
def raw(ds):return ROOT/'data/processed/exp022_dp_benchmark'/ds if ds in DATASETS[:2] else ROOT/'data/processed/exp114_five_dataset_benchmark'/ds
def run_dir(ds,a,r):return RESULT/'runs'/ds/a/f'rep{r}'
def eval_dir(ds,a,r):return RESULT/'evaluation'/ds/a/f'rep{r}'
def arms(ds):return ARMS if ds=='default_credit' else ARMS[:3]
def jobs():
    # Start Default's four conditions together, then rotate within each repeat.
    return [(d,arms(d)[(i+r)%len(arms(d))],r) for group in (DATASETS[:2][::-1],DATASETS[2:])
            for r in range(5) for d in group for i in range(len(arms(d)))]
def environment(gpu=False,slot=0):
    e=dict(os.environ)
    e.update(CUDA_VISIBLE_DEVICES=GPU_UUID if gpu else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',
        PYTHONPATH=os.pathsep.join(map(str,[ROOT/'scripts',ROOT/'baseline',ROOT/'.runtime/exp034_deps',ROOT/'third_party/aim-reference-exp022/mechanisms'])),
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',
        TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',
        XLA_PYTHON_CLIENT_MEM_FRACTION='0.20',JAX_ENABLE_COMPILATION_CACHE='false',
        MPLCONFIGDIR=str(RESULT/'runtime_cache'/f'matplotlib{slot}'),EXP124_SLOT=str(slot))
    if gpu:e.pop('JAX_PLATFORMS',None);e.pop('XLA_FLAGS',None)
    else:e['JAX_PLATFORMS']='cpu'
    return e

def verify(generation=False):
    f=read(FREEZE);assert sha(PROTOCOL)==f['protocol_sha256'],'EXP124 protocol changed'
    for p,h in f['generation_sha256' if generation else 'sha256'].items():assert sha(ROOT/p)==h,'Frozen file changed: '+p
    return read(PROTOCOL)

def memory():
    p=Path('/sys/fs/cgroup');limit=(p/'memory.max').read_text().strip();current=int((p/'memory.current').read_text())
    stat={k:int(v) for k,v in (l.split() for l in (p/'memory.stat').read_text().splitlines())}
    host=next(int(l.split()[1])//1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    # Count inactive file cache as reclaimable; retain a separate4GiB safety reserve.
    reclaim=stat.get('inactive_file',0)
    safe=host if limit=='max' else min(host,max(0,int(limit)-current+reclaim)//1048576)
    return dict(available_mib=safe,raw_headroom_mib=None if limit=='max' else (int(limit)-current)//1048576,
                inactive_file_mib=stat.get('inactive_file',0)//1048576,host_available_mib=host)

def gpu():
    s=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20).strip().split(', ')
    assert s[0]==GPU_UUID
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=20)
    apps=[]
    for line in clients.splitlines():
        x=[v.strip() for v in line.split(',')]
        if len(x)==3:apps.append(dict(uuid=x[0],host_pid=int(x[1]),used_mib=x[2]))
    return dict(uuid=s[0],total_mib=int(s[1]),used_mib=int(s[2]),utilization=int(s[3]),clients=apps)

def local_gpu_jobs():
    ans=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            argv=[x.decode(errors='replace') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if not argv or 'python' not in Path(argv[0]).name:continue
            scripts=[x for x in argv[1:] if x.endswith('.py')]
            if not ((p/'cwd').resolve()==ROOT or any(str(ROOT) in x for x in scripts)):continue
            e=dict(v.split(b'=',1) for v in (p/'environ').read_bytes().split(b'\0') if b'=' in v)
            visible=e.get(b'CUDA_VISIBLE_DEVICES',b'')
            if visible not in (b'',b'-1') and e.get(b'JAX_PLATFORMS')!=b'cpu':
                ans.append(dict(pid=int(p.name),script=Path(scripts[0]).name if scripts else '',gpu=visible.decode()))
        except (OSError,ValueError,PermissionError):pass
    return ans

def progress(s):
    s['updated_kst']=now();save(STATE,s)
    js=s['jobs'];passed=sum(j['generation']=='passed' for j in js);ev=sum(j['evaluation']=='passed' for j in js)
    lines=['# EXP-124 · SL-AIM 관계 자동 선택 · 7개 데이터셋','',f"갱신: {now()} · {s['stage']}",
        f'생성 {passed}/110 · 평가 {ev}/110 · 물리 GPU2 한 개 · 생성 최대4개 병행',
        '', '기존 C0 명칭: SL-AIM / Default 수동11쌍: SL-AIM+Manual. 새 출력과 과거 결과를 섞지 않는다.',
        'private 실패 자동 재시도·좋은 반복 선별·결과표 자동 수정 없음.', '',
        '| 데이터셋 | 설정 | 반복 | 생성 | 평가 | 진행 |','|---|---|---:|---|---|---|']
    for j in js:
        d,a,r=j['dataset'],j['arm'],j['rep'];detail=j.get('detail','');p=run_dir(d,a,r)/'generation_progress.json'
        if j['generation']=='running' and p.exists():
            v=read(p);detail=f"{v.get('stage','adaptive')} · 라운드{v.get('round',0)} · ρ {100*v['rho_used']/v['rho_budget']:.1f}%"
        lines.append(f"| {d} | {LABELS[a]} | {r} | {j['generation']} | {j['evaluation']} | {detail} |")
    lines+=['',f'[실험 기록]({DOC}) · [프로토콜]({PROTOCOL}) · [전체 상태]({STATE})','']
    atomic_text(PROGRESS,'\n'.join(lines))
    integrated_progress(s)


def integrated_progress(s):
    path=ROOT/'김영석/진행현황/현재_3개실험_통합_체크리스트.md'
    if not path.exists():return
    begin='<!-- EXP124_CURRENT_BEGIN -->';end='<!-- EXP124_CURRENT_END -->'
    old=path.read_text()
    if begin in old:old=old.split(begin,1)[0]+old.split(end,1)[1].lstrip('\n')
    h=read(RESULT/'runtime/legacy_dispatch_hold.json') if (RESULT/'runtime/legacy_dispatch_hold.json').exists() else {}
    text=[begin,'## 최근 실험 · EXP122 / EXP123 / EXP124','',f'자동 갱신: {now()} · 전체 동시 GPU 최대1개','',
          '| 실험 | 생성 완료 | 평가 완료 | 현재 단계 |','|---|---:|---:|---|']
    for name,label,total in [('exp122_adult_relation_precision','EXP122',60),('exp123_dp_auto_atoms','EXP123',40)]:
        r=ROOT/'results'/name;p=r/'supervisor_status.json'
        if not p.exists():continue
        st=read(p);count=sum(read(q).get('status')=='passed' for q in (r/'runs').glob('**/run_metadata.json'))
        ev=sum(j.get('evaluation')=='passed' for j in st['jobs'])
        stage='GPU2 병행: 신규 배정 보류·기존 worker 자연 완료' if h and not h.get('released_kst') else st['stage']
        text.append(f'| {label} | {count}/{total} | {ev}/{total} | {stage} |')
    done=sum(j['generation']=='passed' for j in s['jobs']);ev=sum(j['evaluation']=='passed' for j in s['jobs'])
    text += [f"| [EXP124]({PROGRESS}) | {done}/110 | {ev}/110 | {s['stage']} |",'',
             f'[GPU2 병행·이전 배정보류 해제 기록]({RESULT}/runtime/legacy_dispatch_hold.json)',end,'','']
    atomic_text(path,'\n'.join(text)+old)
