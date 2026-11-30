"""Isolated TabDiff non-DP baseline with the existing benchmark evaluation."""
import os
import subprocess
import csv
import io
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from exp022_common import ROOT, DATA, now, sha, read_json, save_json
from exp034_common import atomic_text

RESULT = ROOT/'results/exp067_tabdiff_matched_baseline'
CONFIG = RESULT/'protocol.json'
STATE = RESULT/'supervisor_status.json'
MANIFEST = RESULT/'source_manifest.json'
REPO = ROOT/'TabDiff'
TRAIN_PYTHON = Path('/home/youngseok3/.conda/envs/tabdiff/bin/python')
EVAL_PYTHON = ROOT/'.runtime/envs/privpgd/bin/python'
DOC = ROOT/'experiments/EXP-067_tabdiff_matched_baseline.md'
PROGRESS = ROOT/'김영석/진행현황/TabDiff_Adult_Default_baseline_진행현황.md'
REPORT = ROOT/'결과표/TabDiff_Adult_Default_동일조건_baseline_결과.md'
COMPARISON = ROOT/'결과표/DP_7개방법_대표설정_비교.md'
METRICS = ['mia_auc','mia_tpr1','tstr_pr_auc','tstr_roc_auc','rf_pr_auc','rf_roc_auc','wd1','wd2','wd5','c2st_auc']
LABELS = {'adult':'Adult', 'default_credit':'Default Credit'}

def run_dir(dataset, seed): return RESULT/f'runs/{dataset}/seed{seed}'
def data_dir(dataset): return RESULT/'tabdiff_data'/dataset
def env(gpu=None, evaluation=False):
    value=dict(os.environ)
    value.update(CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',
        PYTHONPATH=str(ROOT/'scripts'),MPLCONFIGDIR=str(RESULT/'runtime_cache/matplotlib'),
        WANDB_MODE='disabled',PYTHONNOUSERSITE='1')
    if evaluation:value['PYTHONPATH']=os.pathsep.join([str(ROOT/'scripts'),str(ROOT/'.runtime/exp034_deps')])
    else:value.pop('PYTHONNOUSERSITE',None)  # Match the validated official TabDiff environment, including this account's installed dependencies.
    return value

def verify_sources():
    for path,digest in read_json(MANIFEST)['sha256'].items():
        if not Path(path).is_file() or sha(path)!=digest:
            raise RuntimeError('Frozen EXP067 input changed: '+path)

def gpu_snapshot():
    def query(args):
        p=subprocess.run(['nvidia-smi',*args,'--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
        return list(csv.reader(io.StringIO(p.stdout)))
    devices=query(['--query-gpu=index,uuid,memory.used,utilization.gpu'])
    processes=query(['--query-compute-apps=gpu_uuid,pid'])
    active={r[0].strip() for r in processes if len(r)==2}
    return [dict(index=int(r[0]),uuid=r[1].strip(),memory_mib=int(r[2]),utilization=int(r[3]),
        idle=int(r[2])<=32 and int(r[3])==0 and r[1].strip() not in active) for r in devices]

def gpu_is_idle(index): return any(r['index']==int(index) and r['idle'] for r in gpu_snapshot())

def update_reports():
    import pandas as pd
    state=read_json(STATE)
    done=sum(j['status']=='passed' for j in state['runs'])
    failed=sum(j['status']=='failed' for j in state['runs'])
    stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST')
    icons={'pending':'⬜ 미완료','waiting':'⏳ GPU 대기','running':'🔄 진행 중','passed':'✅ 완료','failed':'❌ 실패'}
    rows=[]
    for j in state['runs']:
        detail=j.get('step','')
        train=run_dir(j['dataset'],j['seed'])/'training_progress.json'
        if j.get('step')=='train' and train.exists():
            v=read_json(train);detail=f"학습 {v['epoch']}/{v['epochs']} epoch"
        rows.append(f"| {LABELS[j['dataset']]} | {j['seed']} | {icons[j['status']]} | {detail} | {j.get('gpu','—')} |")
    atomic_text(PROGRESS,'# TabDiff · Adult / Default baseline\n\n'+
        f"갱신: {stamp} · {state['stage']} · 완료 {done}/6 · 실패 {failed}\n\n"+
        '공식 TabDiff 비-DP 학습 · 같은 split·열·생성량·평가 · 빈 GPU 1개만 사용 · 자동 순차 실행\n\n'+
        '| 데이터셋 | seed | 작업현황 | 단계 | GPU |\n|---|---:|---|---|---:|\n'+'\n'.join(rows)+
        f'\n\n[실험 기록]({DOC}) · [결과]({REPORT})\n')
    records=[]
    for j in state['runs']:
        if j['status']=='passed':
            v=read_json(run_dir(j['dataset'],j['seed'])/'final_evaluation_summary.json')
            records.append(dict(dataset=j['dataset'],seed=j['seed'],**{m:v[m] for m in METRICS},
                output=str(run_dir(j['dataset'],j['seed'])),synthetic_sha256=v['synthetic_sha256']))
    summary=RESULT/'summary';summary.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(records)
    tables=[]
    if records:
        df.to_csv(summary/'per_run_metrics.csv',index=False)
        mean=df.groupby('dataset')[METRICS].mean();sd=df.groupby('dataset')[METRICS].std(ddof=1)
        mean.to_csv(summary/'mean_metrics.csv');sd.to_csv(summary/'sd_metrics.csv')
        for dataset in LABELS:
            n=sum(r['dataset']==dataset for r in records)
            if not n:continue
            tables += [f'## {LABELS[dataset]} · {n}/3 완료', '', '| 지표 | 평균 ± 표본 SD |','|---|---:|']
            for m in METRICS:
                a,b=mean.loc[dataset,m],sd.loc[dataset,m]
                value=f'{a*100:.2f}% ± {b*100:.2f}pp' if m=='mia_tpr1' else f'{a:.4f} ± {b:.4f}'
                tables.append(f'| {m} | {value} |')
            tables.append('')
    body=f'''# TabDiff · Adult / Default 동일 조건 baseline

상태: {state['stage']} · 완료 {done}/6 · 실패 {failed} · 갱신 {stamp}

**TabDiff는 비-DP 참고 baseline이다. ε=1·δ=10⁻⁶ 보장이 적용되지 않는다.** 경험적 MIA가 낮아도 DP 보장을 뜻하지 않는다.

EXP022와 동일한 Train·schema·Holdout·Test를 사용한다. Adult 2,000행 / Default 2,400행, 독립 학습 seed 0·1·2. 공식 learnable-schedule 모델·8,000 epochs·Train EMA loss에 따른 공식 checkpoint 선택을 사용한다. Holdout/Test는 학습과 checkpoint 선택에서 읽지 않는다. 기존 공식 quantile/ordinal 처리 후 원 단위로 복원한다. 모델 내부 전처리 차이는 기록하며 공개 schema 밖의 후처리/추가 clipping은 하지 않는다.

XGB·RF·MIA·고정 workload WD는 기존 평가 코드 그대로 CPU에서 계산한다. 모든 지표는 연구 진단이며 DP 공개 보장에 포함되지 않는다. C2ST는 참고용이다. 미완료 집계는 잠정값이고, 대표 비교표의 숫자는 6회 모두 검증된 후 추가한다.

'''+ '\n'.join(tables)+f'\n[설정]({DOC}) · [진행]({PROGRESS})\n'
    atomic_text(REPORT,body);atomic_text(summary/'report.md',body)
    document=DOC.read_text()
    if '<!-- AUTO_STATUS_BEGIN -->' in document:
        before=document.split('<!-- AUTO_STATUS_BEGIN -->')[0]
        after=document.split('<!-- AUTO_STATUS_END -->',1)[1]
        atomic_text(DOC,before+'<!-- AUTO_STATUS_BEGIN -->\n\n'+f"{stamp} · {state['stage']} · {done}/6 완료 · 실패 {failed}\n\n"+'\n'.join(rows)+'\n<!-- AUTO_STATUS_END -->'+after)
