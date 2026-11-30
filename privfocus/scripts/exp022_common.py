"""Shared paths, immutable protocol, public schema and audit helpers for EXP-022."""
from pathlib import Path
import json, hashlib, os
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'results/exp022_dp_benchmark'
DATA=ROOT/'data/processed/exp022_dp_benchmark'
CHECKLIST=ROOT/'김영석/checklist/DP_4DATASET_3MODEL_CHECKLIST.md'
CONFIG=RESULT/'protocol.json'

def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)
def read_json(path):return json.loads(Path(path).read_text())

def protocol():
    return dict(experiment='EXP-022',adjacency='record-level add/remove',epsilon=[1,3,10],delta=1e-6,
      seeds=[0,1,2],split_seed=42,split_fractions=[.8,.1,.1],bin_count=32,
      duplicate_grouping='exact X+target after common schema/string spelling; before model-specific discretization',
      synthetic_n_rule='floor(0.8 * public_benchmark_n / 1000) * 1000',
      benchmark_n=dict(adult=48842,default_credit=30000,census_income_kdd=50000,bank_marketing=45211),
      synthetic_n=dict(adult=39000,default_credit=24000,census_income_kdd=40000,bank_marketing=36000),
      aim=dict(max_model_size=80,max_iters=1000,max_cells=10000,degree=2,rounds=None),
      privpgd=dict(iters=1000,n_particles=100000,lr=.1,scheduler_step=50,scheduler_gamma=.75,
        num_projections=10,scale_reg=0.,p_mask=80,batch_size=5,iters_proj=1750,num_projections_proj=200,
        scheduler_step_proj=100,scheduler_gamma_proj=.8),
      tabpe=dict(iterations=15,sampling_iterations=5,variation_degree=3,mutation_rate_init=.5,
        mutation_rate_final=.02,gamma=.2,cat_weight=1/3,count_epsilon_fraction=.02,count_delta_fraction=.1,
        count_smoothing=1.,count_algorithm='analytic Gaussian, full public class vector, add/remove L2 sensitivity 1',
        class_allocation='clip noisy counts at 0; add public smoothing 1; reserve one row/class; largest-remainder allocation',
        nearest_neighbor_backend='official torch L2 with private-query batching only; exact candidate search'),
      evaluation=dict(seed=42,xgboost=dict(n_estimators=300,max_depth=4,learning_rate=.05,subsample=.9,
        colsample_bytree=.9,tree_method='hist',n_jobs=4),distance_query_n_per_group=2000,
        distance_reference_n=10000,pair_evaluation_max_rows=10000,bootstrap_repeats=200,
        gpu=False,metric_release='non-DP research diagnostics; not protected by generator DP'),
      execution=dict(allowed_gpus=[0,1,2],max_concurrent=3,main_launch_limit=3,main_batch_dataset='default_credit',
        main_batch_epsilon=3,main_batch_seed=0,smoke='all 12 dataset/model pairs with full final generation config, eps=3 seed=0',
        gpu_idle_memory_mib=64,threads=4,max_job_hours=48,wait_for_free_gpu=True),
      domain_policy='Official categorical dictionaries; fixed researcher-specified numerical clipping constants. These are policy bounds, not claimed official maxima or raw min/max estimates.',
      formal_guarantee_scope='Fixed public schema/domain/workload and supplied Train; split construction, validation reports and research evaluation metrics are not DP releases.')

def codebook(path):
    values={}
    for line in Path(path).read_text().splitlines():
        if line.startswith('|') or ':' not in line:continue
        key,raw=line.split(':',1);key=key.strip();raw=raw.strip().removesuffix('.')
        if not key or not key[0].islower():continue
        values[key]=None if raw=='continuous' else [v.strip() for v in raw.split(',')]
    return values

def schema_for(dataset):
    raw=ROOT/'data/raw';spec={};missing='__MISSING__';unknown='__UNKNOWN__'
    def cat(col,values):
        spec[col]=dict(type='cat',categories=list(dict.fromkeys([str(v) for v in values]+[missing,unknown])),
                       source='official dataset dictionary / fixed public code domain with reserved missing/unknown')
    def num(col,lo,hi):
        spec[col]=dict(type='int',min=lo,max=hi,source='pre-registered researcher clipping policy; not an official maximum; never fit on Train min/max')
    if dataset=='adult':
        book=codebook(raw/'adult/adult.names')
        for col,vals in book.items():
            if col in {'fnlwgt','education-num'}:continue
            if vals is not None:cat(col,vals)
        for c,lo,hi in [('age',0,120),('capital-gain',0,100000),('capital-loss',0,10000),('hours-per-week',0,168)]:num(c,lo,hi)
        target='income';spec[target]=dict(type='cat',categories=['<=50K','>50K'],source='UCI Adult target definition')
        columns=['age','workclass','education','marital-status','occupation','relationship','race','sex','capital-gain','capital-loss','hours-per-week','native-country',target]
        dropped=['fnlwgt','education-num']
    elif dataset=='default_credit':
        num('LIMIT_BAL',0,2000000);num('AGE',0,120)
        for c,v in [('SEX',[1,2]),('EDUCATION',range(7)),('MARRIAGE',range(4))]:cat(c,v)
        for c in ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']:cat(c,range(-2,10))
        for i in range(1,7):num('BILL_AMT'+str(i),-2000000,2000000);num('PAY_AMT'+str(i),0,2000000)
        target='default payment next month';spec[target]=dict(type='cat',categories=['0','1'],source='UCI binary default target')
        columns=['LIMIT_BAL','SEX','EDUCATION','MARRIAGE','AGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']+['BILL_AMT'+str(i) for i in range(1,7)]+['PAY_AMT'+str(i) for i in range(1,7)]+[target]
        dropped=['ID']
    elif dataset=='census_income_kdd':
        book=codebook(raw/'census_income_kdd/census-income.names')
        for col,vals in book.items():
            if col=='instance weight':continue
            if vals is not None:cat(col,vals)
        for c,lo,hi in [('age',0,120),('wage per hour',0,100000),('capital gains',0,100000),('capital losses',0,100000),('dividends from stocks',0,100000),('num persons worked for employer',0,6),('weeks worked in year',0,52)]:num(c,lo,hi)
        target='income';spec[target]=dict(type='cat',categories=['- 50000.','50000+.'],source='official Census-Income KDD target definition')
        columns=[c for c in book if c!='instance weight']+[target];dropped=['instance weight']
    elif dataset=='bank_marketing':
        groups=dict(job=['admin.','unknown','unemployed','management','housemaid','entrepreneur','student','blue-collar','self-employed','retired','technician','services'],
          marital=['married','divorced','single'],education=['unknown','secondary','primary','tertiary'],default=['yes','no'],housing=['yes','no'],loan=['yes','no'],
          contact=['unknown','telephone','cellular'],month=['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'],poutcome=['unknown','other','failure','success'])
        for c,v in groups.items():cat(c,v)
        for c,lo,hi in [('age',0,120),('balance',-1000000,1000000),('day',1,31),('campaign',0,1000),('pdays',-1,3650),('previous',0,1000)]:num(c,lo,hi)
        target='y';spec[target]=dict(type='cat',categories=['no','yes'],source='UCI Bank Marketing binary target')
        columns=['age','job','marital','education','default','balance','housing','loan','contact','day','month','campaign','pdays','previous','poutcome',target];dropped=['duration']
    else:raise ValueError(dataset)
    assert set(columns)==set(spec),(dataset,set(columns)-set(spec),set(spec)-set(columns))
    return dict(dataset=dataset,columns=columns,target=target,dropped=dropped,fields={c:spec[c] for c in columns},
                missing_value=missing,unknown_value=unknown,domain_selection='Codebooks and explicit fixed policy constants; no observed min/max/category fitting')
