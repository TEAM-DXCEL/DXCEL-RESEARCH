"""EXP-108 paths, immutable design and single-GPU execution helpers."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
from exp022_common import ROOT, read_json as read, save_json as save, sha

RESULT = ROOT / 'results/exp108_c0_payment_relations'
DATA = ROOT / 'data/processed/exp060_signedlog_bins/default_credit'
PROTOCOL = RESULT / 'protocol.json'
STATE = RESULT / 'supervisor_status.json'
DOC = ROOT / 'experiments/EXP-108_c0_payment_relations.md'
PROGRESS = ROOT / '김영석/진행현황/EXP108_C0_상환액관계_실험설계.md'
AIM_PY = ROOT / '.runtime/envs/aim/bin/python'
EVAL_PY = ROOT / '.runtime/envs/privpgd/bin/python'
EXTRA = {'C0': [],
         'Pchain': [(f'PAY_AMT{i}', f'PAY_AMT{i+1}') for i in range(1, 6)],
         'P6': [(f'PAY_AMT{i}', 'PAY_AMT6') for i in range(1, 6)]}
ORDER = [(c, r) for r, order in enumerate([
    ['C0', 'Pchain', 'P6'], ['Pchain', 'P6', 'C0'], ['P6', 'C0', 'Pchain']]) for c in order]

def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()

def run_dir(c, r):
    return RESULT / 'runs' / c / f'rep{r}'

def forced(c):
    base = read(ROOT / 'results/exp068_aim_multires_target/protocol.json')['forced_pairs']['default_credit']
    return list(dict.fromkeys([tuple(p) for p in base] + EXTRA[c]))

def verify(protocol=None, generation=False):
    p = protocol or read(PROTOCOL)
    if sha(PROTOCOL)!=read(RESULT/'freeze_record.json')['protocol_sha256']:
        raise RuntimeError('EXP108 frozen protocol changed')
    for rel, digest in p['generation_sha256' if generation else 'frozen_sha256'].items():
        if sha(ROOT / rel) != digest:
            raise RuntimeError('EXP108 frozen file changed: ' + rel)
    return p

def env(gpu=None):
    e = dict(os.environ)
    e.update(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
             JAX_PLATFORMS='cpu' if gpu is None else 'cuda',
             PYTHONPATH=os.pathsep.join([str(ROOT/'scripts'), str(ROOT/'.runtime/exp034_deps')]),
             PYTHONNOUSERSITE='1', PYTHONHASHSEED='0', OMP_NUM_THREADS='4',
             OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
             XLA_PYTHON_CLIENT_PREALLOCATE='false')
    return e

def snapshot():
    def query(q):
        raw = subprocess.check_output(['nvidia-smi', '--query-'+q,
            '--format=csv,noheader,nounits'], text=True, timeout=20)
        return [[c.strip() for c in r] for r in csv.reader(raw.splitlines()) if r]
    devices = query('gpu=index,uuid,memory.used,utilization.gpu')
    processes = query('compute-apps=gpu_uuid,pid,used_memory')
    mine = []
    for row in processes:
        try:
            if (Path('/proc')/row[1]).stat().st_uid == os.getuid():
                mine.append(row)
        except (FileNotFoundError, PermissionError):
            pass
    active = {r[0] for r in processes}
    return dict(checked_kst=now(), devices=[dict(index=int(r[0]), uuid=r[1],
        memory_mib=int(r[2]), utilization=int(r[3]),
        idle=int(r[2])<=32 and int(r[3])==0 and r[1] not in active) for r in devices],
        processes=processes, same_user_processes=mine)

def single_user_lock():
    p = ROOT / '.runtime/exp108_single_gpu.lock'
    h = p.open('a+')
    fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return h

def persist(s):
    s['updated_kst'] = now()
    save(STATE, s)
    rows=[]
    done=sum(j['status']=='passed' for j in s['jobs'])
    for j in s['jobs']:
        detail=j.get('detail', '')
        f=run_dir(j['condition'],j['rep'])/'generation_progress.json'
        if j['status']=='running' and f.exists():
            v=read(f)
            detail=f"적응 측정 {v['round']}회 · DP 예산 {100*v['rho_used']/v['rho_budget']:.1f}%"
        rows.append(f"| {j['condition']} | {j['rep']} | {j['status']} | {detail} | {j.get('gpu','—')} |")
    text = '\n'.join(['# EXP-108 · C0 월별 상환액 관계 실험', '',
        f"갱신: {s['updated_kst']} · {s['stage']} · 생성 완료 {done}/9", '',
        'GPU 최대 1개 · 모든 생성 순차 실행 · 실패한 private 실행 자동 재시도 없음.',
        'C0 / 인접 상환액 5쌍 Pchain / PAY_AMT6 중심 5쌍 P6(주 후보), 각각 3회.', '',
        '| 조건 | 반복 | 상태 | 진행 | 물리 GPU |', '|---|---:|---|---|---:|', *rows, '',
        '9회 생성 완료 후 CPU에서 동결 v3.4 평가와 관계·범주형 진단을 수행한다.',
        '같은 ε에서 Fidelity 개선만으로 세 축 목표 달성을 판정하지 않는다.', '',
        f'[실험 설계]({DOC}) · [실행 상태]({STATE})', ''])
    tmp=PROGRESS.with_suffix('.tmp'); tmp.write_text(text); tmp.replace(PROGRESS)
    if DOC.exists():
        old=DOC.read_text()
        start,end='<!-- AUTO_STATUS_BEGIN -->','<!-- AUTO_STATUS_END -->'
        if start in old and end in old:
            detail=f"{s['updated_kst']} · {s['stage']} · 생성 완료 {done}/9 · 물리 GPU {s.get('gpu','—')} · 동시 최대1개"
            new=old.split(start)[0]+start+'\n'+detail+'\n'+end+old.split(end,1)[1]
            tmp=DOC.with_suffix('.tmp');tmp.write_text(new);tmp.replace(DOC)
