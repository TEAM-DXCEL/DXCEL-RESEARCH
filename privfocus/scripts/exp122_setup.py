"""Authorize the specified campaign, public evaluation precheck and pre-private freeze."""
import argparse
import ast
import sys
from exp122_common import *

def setup():
    assert not PROTOCOL.exists(),'Do not overwrite an existing protocol'
    plan=read(RESULT/'design_plan.json')
    cfg=dict(plan,approved_for_private_run=True,implementation_complete=True,
        status='execution_authorized_pending_public_validation',
        authorization=dict(user_request='GPU 2번 비어있다. 거기서 실험 진행해줘. 무조건 한개만 사용해야해서',recorded_kst=now()),
        gpu_uuid=GPU_UUID,
        aim=dict(max_model_size=80,max_iters=1000,rounds=None),sampling_seed_base=1220000,
        order=[dict(arm=a,rep=r) for a,r in jobs()],
        ram_admission_mib=dict(public_cpu=2048,public_gpu=3072,private=4096,evaluation=8192),
        documentation='experiments/EXP-122_adult_relation_precision.md')
    import math
    edges={}
    schema=read(BASE/'schema.json')
    for c in COLS:
        u=int(schema['fields'][c]['max'])
        lo,hi=math.log1p(1),math.log1p(u+1)
        e=[math.ceil(math.expm1(lo+(hi-lo)*j/8)) for j in range(9)]
        e[0]=1;e[-1]=u+1;assert len(set(e))==9;edges[c]=e
    save(RESULT/'public_evaluation_bins.json',edges)
    save(PROTOCOL,cfg)
    save(RESULT/'authorization.json',cfg['authorization'])
    save(STATE,dict(stage='구현 완료 · 공개 검증 대기',jobs=[dict(arm=a,rep=r,preprocess='pending',generation='pending',evaluation='pending') for a,r in jobs()],started_kst=now()))
    progress(read(STATE))

def eval_precheck():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import eval_v3_checks as K
    import eval_v3
    proof=read(ROOT/'results/exp116_c0_low_epsilon/lineage/adult.json')
    assert proof['passed'] and sha(BASE/'train_discrete.csv')==proof['signedlog_sha256']
    assert sha(RAW/'train.csv')==proof['registered_source_sha256']
    K.REGISTRY['adult']['train_inputs'][proof['signedlog_sha256']]=('existing EXP116 C0 lineage',str(ROOT/'results/exp116_c0_low_epsilon/lineage/adult.json'))
    src=ROOT/'results/exp116_c0_low_epsilon/runs/adult/e0.5/rep0'
    m=RESULT/'tests/eval_existing_manifest.json'
    save(m,dict(outputs=[dict(dataset='adult',label='existing_check_only',seed=0,id='existing',value_format='decoded',path=str(src/'synthetic.csv'),generation_metadata=str(src/'run_metadata.json'))]))
    sys.argv=['eval_v3.py','--manifest',str(m),'--out',str(RESULT/'tests/eval_existing_check'),'--check-only']
    eval_v3.main()
    save(RESULT/'tests/evaluation_precheck.json',dict(passed=True,new_private_queries=0,new_metric_computations=0,
        existing_output_only=True,finished_kst=now()))

def closure(seeds):
    """Freeze transitive project Python imports without importing scientific libraries."""
    pending=list(seeds);seen=set()
    while pending:
        p=Path(pending.pop()).resolve()
        if p in seen or not p.is_file():continue
        seen.add(p)
        try:t=ast.parse(p.read_text())
        except (SyntaxError,UnicodeError):continue
        for node in ast.walk(t):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for mod in modules:
                rel=Path(*mod.split('.'))
                for parent in [ROOT/'scripts',ROOT/'baseline',ROOT/'third_party/aim-reference-exp022/mechanisms']:
                    q=parent/rel.with_suffix('.py')
                    if q.exists():pending.append(q)
    return seen

def freeze():
    assert not FREEZE.exists(),'Do not refreeze a started campaign'
    for name in ['binning.json','aim_cpu_cache_cleanup.json','relation_precision.json','analysis.json','evaluation_precheck.json']:
        assert read(RESULT/'tests'/name)['passed'],name
    for arm in ARMS:
        assert read(RESULT/'tests/gpu'/arm/'run_metadata.json')['status']=='passed'
    cfg=read(PROTOCOL);cfg.update(public_validation_passed=True,status='frozen_execution_authorized',source_freeze=str(FREEZE),execution_blockers=[])
    save(PROTOCOL,cfg)
    seeds=list((ROOT/'scripts').glob('exp122*.py'))+[ROOT/'scripts/privtree_public.py',ROOT/'scripts/prepare_exp060_data.py',ROOT/'scripts/eval_v3.py',ROOT/'scripts/eval_v3_checks.py']
    paths=closure(seeds)
    # Freeze actual MBI/JAX helper and dpmm/OpenDP scientific package sources.
    for folder in [ROOT/'.runtime/exp034_deps',ROOT/'third_party/aim-reference-exp022',
                   ROOT/'.runtime/envs/dpmm/lib/python3.11/site-packages/dpmm']:
        paths.update(folder.rglob('*.py'))
    import eval_v3_checks as K
    paths.update(ROOT/p for p in K.FROZEN_CODE)
    paths.update([RESULT/'public_evaluation_bins.json',K.PROTOCOL_FILE,K.PROTOCOL_CHANGES,ROOT/'results/exp116_c0_low_epsilon/lineage/adult.json'])
    # generation checks must not open Holdout/Test: include them only in evaluation hash set.
    generation={str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file() and p.is_relative_to(ROOT)}
    for folder,names in [(BASE,['schema.json','domain.json','inverse.json','workload.json','train_discrete.csv']),
                         (RAW,['schema.json','domain.json','inverse.json','workload.json','train.csv'])]:
        for name in names:generation[str((folder/name).relative_to(ROOT))]=sha(folder/name)
    allhash=dict(generation)
    for name in ['holdout.csv','test.csv']:allhash[str((RAW/name).relative_to(ROOT))]=sha(RAW/name)
    save(FREEZE,dict(frozen_kst=now(),protocol_sha256=sha(PROTOCOL),generation_sha256=generation,sha256=allhash,
        private_operations_started=0,original_frozen_sources_modified=False,public_validation_passed=True))
    save(RESULT/'tests/validation_complete.json',dict(passed=True,finished_kst=now(),frozen_files=len(allhash)))
    p=read(RESULT/'design_plan.json');p.update(approved_for_private_run=True,implementation_complete=True,
        public_validation_passed=True,status='execution_authorized_frozen',source_freeze=str(FREEZE),gpu_assigned=2)
    save(RESULT/'design_plan.json',p)
    print('Frozen EXP122',len(allhash),'files; approved GPU2 only',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','eval-precheck','freeze']);a=p.parse_args()
    {'setup':setup,'eval-precheck':eval_precheck,'freeze':freeze}[a.mode]()
