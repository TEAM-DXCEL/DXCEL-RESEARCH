"""EXP139 isolated, CPU, table-AIM lineage and immutable science inputs."""
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import hashlib, json, os, pickle, secrets, sys

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results/exp139_atom_coverage_defer'
PROTOCOL = RESULT / 'protocol.json'
PROPOSAL = RESULT / 'execution_proposal.json'
FREEZE = RESULT / 'freeze_record.json'
STATE = RESULT / 'supervisor_status.json'
DOC = ROOT / 'experiments/EXP-139_atom_coverage_defer.md'
PROGRESS = ROOT / '김영석/진행현황/EXP139_특수값_관계제어_결합.md'
AIM_PY = ROOT / '.runtime/envs/aim/bin/python'
EVAL_PY = ROOT / '.runtime/envs/privpgd/bin/python'
SOURCE = ROOT / 'third_party/aim-reference-exp022/mechanisms'
sys.path.insert(0,str(SOURCE))
DATASETS = ('adult', 'default_credit', 'bank_marketing', 'shoppers', 'magic', 'acs_mobility_ca', 'california_housing')
ARMS = ('AIM_ATOM_QBIN_COVERAGE_DEFER',)

def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')

def eta(seconds):
    return (datetime.now(ZoneInfo('Asia/Seoul'))+timedelta(seconds=seconds)).isoformat(timespec='seconds')

def read(p):
    return json.loads(Path(p).read_text())

def atomic(p, content, binary=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    with t.open('wb' if binary else 'w') as f:
        f.write(content);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def save(p,v):
    atomic(p,json.dumps(v,ensure_ascii=False,indent=2,default=str)+'\n')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def folder(ds):
    cfg=read(PROTOCOL if PROTOCOL.exists() else PROPOSAL)
    return Path(cfg['bindings'][ds]['baseline_input'])

def run_dir(ds,arm,rep):
    return RESULT/'runs'/ds/arm/f'rep{rep}'

def jobs():
    return [(ds, ARMS[0], rep) for rep in range(5) for ds in DATASETS]

def env(evaluate=False):
    e=dict(os.environ)
    e.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',PYTHONUNBUFFERED='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTHONNOUSERSITE='1',
             OMP_NUM_THREADS='1' if evaluate else '2',OPENBLAS_NUM_THREADS='1' if evaluate else '2',
             MKL_NUM_THREADS='1' if evaluate else '2',NUMEXPR_NUM_THREADS='1',
             XLA_FLAGS='--xla_cpu_parallel_codegen_split_count=1',
             JAX_ENABLE_COMPILATION_CACHE='false',XLA_PYTHON_CLIENT_PREALLOCATE='false',
             PYTHONPATH=os.pathsep.join([str(ROOT/'scripts'),str(ROOT/'baseline'),str(ROOT/'.runtime/exp034_deps')]),
             MPLCONFIGDIR=str(RESULT/'runtime_cache/matplotlib'),WANDB_MODE='disabled')
    return e

def verify(evaluation=False):
    f=read(FREEZE)
    for p,h in f['sha256' if evaluation else 'generation_sha256'].items():
        assert sha(ROOT/p)==h,'Frozen file changed: '+p
    return read(PROTOCOL)

class Journal:
    def __init__(self,out,cap):
        self.path=Path(out)/'privacy_journal.json';self.cap=float(cap)
        self.data=read(self.path) if self.path.exists() else dict(cap=self.cap,used=0.,entries=[])
        if not self.path.exists():save(self.path,self.data)
        assert abs(self.data['cap']-self.cap)<1e-12
        assert abs(sum(e['rho'] for e in self.data['entries'])-self.data['used'])<1e-10
    def reserve(self,rho,operation,**details):
        rho=float(rho);assert rho>=0
        used=self.data['used']+rho
        assert used<=self.cap*(1+1e-9),'DP budget exceeded'
        self.data['entries'].append(dict(operation=operation,rho=rho,**details))
        self.data['used']=used;save(self.path,self.data)

class Store:
    """Only DP transcript/model state. An uncertain reserved query is never replayed."""
    def __init__(self,out,journal,descriptor):
        self.out=Path(out);self.path=self.out/'checkpoints/latest.json'
        self.journal=journal;self.descriptor=descriptor
    def load(self):
        if not self.path.exists():return None
        p=read(self.path)
        assert p['descriptor']==self.descriptor,'Checkpoint descriptor mismatch'
        assert p['journal_entries']==len(self.journal.data['entries']),'Uncommitted DP query: replay forbidden'
        path=self.path.parent/p['data_file'];assert sha(path)==p['sha256']
        with path.open('rb') as f:state=pickle.load(f)
        if 'public_postprocess_rng_state' in state:
            import numpy as np
            np.random.set_state(state['public_postprocess_rng_state'])
        return state
    def commit(self,state):
        import numpy as np
        # This is the public sampling/graph RNG, independent of the secret DP Generator.
        state['public_postprocess_rng_state']=np.random.get_state()
        directory=self.path.parent;directory.mkdir(exist_ok=True)
        seq=read(self.path)['sequence']+1 if self.path.exists() else 0
        data=directory/f'checkpoint_{seq:06d}.pkl'
        atomic(data,pickle.dumps(state,protocol=5),True)
        save(self.path,dict(sequence=seq,data_file=data.name,sha256=sha(data),
            descriptor=self.descriptor,journal_entries=len(self.journal.data['entries']),
            phase=state['phase'],updated_kst=now(),contains_raw_statistics=False,
            contains_secret_rng_state=False))
        for old in sorted(directory.glob('checkpoint_*.pkl'))[:-2]:old.unlink()

def resumable(out):
    try:
        p=read(Path(out)/'checkpoints/latest.json');j=read(Path(out)/'privacy_journal.json')
        return p['journal_entries']==len(j['entries']) and sha(Path(out)/'checkpoints'/p['data_file'])==p['sha256']
    except (FileNotFoundError,KeyError,ValueError):return False

def pid_alive(meta):
    try:
        p=Path('/proc')/str(meta['pid']);s=(p/'stat').read_text().split(') ',1)[1].split()
        return s[0]!='Z' and int(s[19])==meta['pid_start_ticks'] and b'exp139_worker.py' in (p/'cmdline').read_bytes()
    except (KeyError,FileNotFoundError,ProcessLookupError):return False


PARENT = ROOT / 'results/exp131_132_dp_quantile_bins'

def prefix_dir(ds,rep,public=False):
    return PARENT/('public_prefixes' if public else 'prefixes')/ds/f'rep{rep}'

BASELINE = ROOT / 'results/exp133_aim_coverage'
