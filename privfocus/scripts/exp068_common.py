"""Isolated, preregistered AIM measurement-resolution experiment."""
import os
from pathlib import Path
from exp022_common import ROOT, DATA, read_json, save_json, sha, now
from exp034_common import atomic_text
from exp060_common import AIM_DATA, AIM_PYTHON, PYTHON

RESULT = ROOT / 'results/exp068_aim_multires_target'
CONFIG = RESULT / 'protocol.json'
MANIFEST = RESULT / 'source_manifest.json'
STATE = RESULT / 'supervisor_status.json'
DOC = ROOT / 'experiments/EXP-068_aim_multires_target.md'
PROGRESS = ROOT / '김영석/진행현황/AIM_관계별정밀도_3way_진행현황.md'
REPORT = ROOT / '결과표/DP_AIM_관계별정밀도_3way_결과.md'
ARMS = {'C0': dict(multires=False, target3=False),
        'R': dict(multires=True, target3=False),
        'T': dict(multires=False, target3=True),
        'RT': dict(multires=True, target3=True)}
LABELS = {'adult': 'Adult', 'default_credit': 'Default Credit'}
TARGET_PAIRS = {
    'adult': [('capital-gain', 'hours-per-week'), ('age', 'education'),
              ('education', 'occupation'), ('marital-status', 'relationship')],
    'default_credit': [('PAY_0', 'BILL_AMT1'), ('PAY_0', 'PAY_AMT1'),
                       ('PAY_0', 'LIMIT_BAL'), ('PAY_2', 'PAY_AMT2')]}

def run_dir(dataset, arm, seed):
    return RESULT / 'runs' / dataset / arm / f'seed{seed}'

def env(gpu=None):
    e = dict(os.environ)
    e.update(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
             PYTHONPATH=os.pathsep.join([str(ROOT / 'scripts'), str(ROOT / '.runtime/exp034_deps')]),
             PYTHONNOUSERSITE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
             MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
             XLA_PYTHON_CLIENT_PREALLOCATE='false')
    return e

def verify_sources():
    for p, h in read_json(MANIFEST)['sha256'].items():
        if not Path(p).is_file() or sha(p) != h:
            raise RuntimeError('Frozen input changed: ' + p)

def baseline_folder(dataset, seed):
    if dataset == 'adult':
        return ROOT / f'results/exp065_aim_only_ablation/runs/AL/adult/eps1_seed{seed}'
    return ROOT / f'results/exp064_budget_split_forced/aim_init/aim_only/default_credit/eps1_seed{seed}/initialization'

def update_progress(state):
    icons = {'pending': '⬜ 미완료', 'running': '🔄 진행중', 'waiting': '⏳ GPU 대기',
             'passed': '✅ 완료', 'failed': '❌ 실패'}
    jobs = state['jobs']
    finished = sum(j['status'] == 'passed' for j in jobs)
    lines = ['# AIM 관계별 정밀도 · target 3-way 실험', '',
             f"갱신: {now()} · {state['stage']} · 완료 {finished}/{len(jobs)}", '',
             'C0: 개선된 AIM / R: 2-way 정밀도 조절 / T: target 3-way / RT: 둘 다', '',
             '| 데이터셋 | 조건 | seed | 작업현황 | 단계 | GPU |', '|---|---|---:|---|---|---:|']
    for j in jobs:
        detail = j.get('step', '')
        p = run_dir(j['dataset'], j['arm'], j['seed']) / 'generation_progress.json'
        if j.get('step') == 'generate' and p.exists():
            v = read_json(p)
            detail = f"DP 측정 {v['round']}회 · 예산 {100*v['rho_used']/v['rho_budget']:.1f}%"
        lines.append(f"| {LABELS[j['dataset']]} | {j['arm']} | {j['seed']} | {icons[j['status']]} | {detail} | {j.get('gpu', '—')} |")
    refs = state.get('baseline_completed', 0)
    lines += ['', f'기존 AL/AF 출력 RF·privacy 진단: {refs}/20 · 원본 재측정 없음.', '',
              f'[실험 문서]({DOC}) · [결과]({REPORT})']
    atomic_text(PROGRESS, '\n'.join(lines) + '\n')
    if DOC.exists():
        old = DOC.read_text()
        start, end = '<!-- AUTO_STATUS_BEGIN -->', '<!-- AUTO_STATUS_END -->'
        info = f"{state['stage']} · 생성·평가 완료 {finished}/{len(jobs)} · 기존 출력 평가 {refs}/20 · {now()}"
        if start in old:
            old = old.split(start)[0] + start + '\n' + info + '\n' + end + old.split(end)[1]
        atomic_text(DOC, old)

def persist(state):
    state['updated_utc'] = now()
    save_json(STATE, state)
    update_progress(state)
