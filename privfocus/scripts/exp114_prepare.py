"""Prepare new benchmark inputs; never modify any existing dataset or source."""
import ast
import copy
import itertools
import shutil
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from exp114_common import *


def cat(values):
    return dict(type='cat', categories=[str(v) for v in values], source='Fixed public codebook; no Train category fit')


def num(lo,hi,integer=False,log=False,missing=0):
    return dict(type='int' if integer else 'float',min=lo,max=hi,c0_log=log,missing_value=missing,
                source='Explicit researcher clipping policy fixed before synthetic results; not claimed official extrema')


def schemas():
    bank=read(ROOT/'data/processed/exp022_dp_benchmark/bank_marketing/schema.json')
    for c,f in bank['fields'].items():
        if f['type']=='cat':
            f['categories']=[v for v in f['categories'] if v not in ('__MISSING__','__UNKNOWN__')]
            f['source']='Public UCI dictionary; structural reservation tokens are not real values'
        else:f.update(c0_log=c in ('balance','campaign','pdays','previous'),missing_value=0)
    bank['task']='classification'
    shoppers=dict(Administrative=num(0,1000,True,True),Administrative_Duration=num(0,86400,log=True),
        Informational=num(0,1000,True,True),Informational_Duration=num(0,86400,log=True),
        ProductRelated=num(0,10000,True,True),ProductRelated_Duration=num(0,86400,log=True),
        BounceRates=num(0,1),ExitRates=num(0,1),PageValues=num(0,100000,log=True),SpecialDay=num(0,1),
        Month=cat(['Jan','Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec']),
        OperatingSystems=cat(range(1,9)),Browser=cat(range(1,14)),Region=cat(range(1,10)),TrafficType=cat(range(1,21)),
        VisitorType=cat(['Returning_Visitor','New_Visitor','Other']),Weekend=cat(['False','True']),Revenue=cat(['False','True']))
    magic=dict(fLength=num(0,1000,log=True),fWidth=num(0,1000,log=True),fSize=num(0,10),fConc=num(0,1),fConc1=num(0,1),
        fAsym=num(-1000,1000,log=True),fM3Long=num(-1000,1000,log=True),fM3Trans=num(-1000,1000,log=True),
        fAlpha=num(0,180),fDist=num(0,1000,log=True),**{'class':cat(['h','g'])})
    acs=dict(AGEP=num(19,34,True),SCHL=cat(range(1,25)),MAR=cat(range(1,6)),SEX=cat([1,2]),DIS=cat([1,2]),
        CIT=cat(range(1,6)),MIL=cat(range(1,5)),ANC=cat(range(1,5)),NATIVITY=cat([1,2]),RELP=cat(range(18)),
        DEAR=cat([1,2]),DEYE=cat([1,2]),DREM=cat([1,2]),RAC1P=cat(range(1,10)),GCL=cat([0,1,2]),
        COW=cat(range(10)),ESR=cat(range(1,7)),WKHP=num(0,99,True,True),JWMNP=num(0,200,True,True),
        PINCP=num(-100000,1500000,True,True),same_address_1year=cat([0,1]))
    housing=dict(MedInc=num(0,20),HouseAge=num(0,100),AveRooms=num(0,1000,log=True),AveBedrms=num(0,1000,log=True),
        Population=num(0,100000,log=True),AveOccup=num(0,10000,log=True),Latitude=num(32,42),Longitude=num(-125,-114),
        MedHouseVal=num(0,6))
    out={'bank_marketing':bank}
    for ds,fields,t in [('shoppers',shoppers,'Revenue'),('magic',magic,'class'),('acs_mobility_ca',acs,'same_address_1year'),('california_housing',housing,'MedHouseVal')]:
        out[ds]=dict(dataset=ds,columns=list(fields),fields=fields,target=t,
                     task='regression' if ds=='california_housing' else 'classification',
                     dropped=['ESP'] if ds=='acs_mobility_ca' else [],domain_selection='Public codebooks + fixed clipping constants, no private min/max fit')
    return out


def clean(frame,schema):
    result=pd.DataFrame(index=frame.index);quality=[]
    for c,f in schema['fields'].items():
        s=frame[c]
        if f['type']=='cat':
            if pd.api.types.is_bool_dtype(s):s=s.astype(str)
            elif pd.api.types.is_numeric_dtype(s):s=s.fillna(0).map(lambda x:str(int(x)))
            else:s=s.astype(str).str.strip()
            invalid=~s.isin(f['categories'])
            if invalid.any():raise ValueError(f'Outside public codebook: {c}: {s[invalid].unique().tolist()}')
            result[c]=s
        else:
            s=pd.to_numeric(s,errors='raise');missing=int(s.isna().sum())
            s=s.fillna(f.get('missing_value',0));result[c]=s.clip(f['min'],f['max'])
            if f['type']=='int':result[c]=result[c].astype('int64')
            quality.append(dict(column=c,missing_filled=missing,clipped_low=int((s<f['min']).sum()),clipped_high=int((s>f['max']).sum())))
    return result[schema['columns']],quality


def encoding(frame,schema,c0=False):
    encoded=pd.DataFrame(index=frame.index);domain={};inv={}
    for c,f in schema['fields'].items():
        s=frame[c]
        if f['type']=='cat':
            domain[c]=len(f['categories']);inv[c]=dict(kind='cat',values=f['categories'])
            encoded[c]=s.map({v:i for i,v in enumerate(f['categories'])}).astype('int64')
            continue
        lo,hi=f['min'],f['max']
        if f['type']=='int' and hi-lo+1<=32:
            domain[c]=hi-lo+1;encoded[c]=s.astype('int64')-lo;inv[c]=dict(kind='integer',min=lo,max=hi)
        elif c0 and f.get('c0_log'):
            atoms=[a for a in (0,-1) if lo<=a<=hi]
            forward=lambda x:np.sign(x)*np.log1p(np.abs(x))
            edges=np.linspace(forward(lo),forward(hi),32-len(atoms)+1)
            mids=(edges[:-1]+edges[1:])/2
            centers=list(atoms)+(np.sign(mids)*np.expm1(np.abs(mids))).tolist()
            if f['type']=='int':centers=list(atoms)+np.rint(centers[len(atoms):]).clip(lo,hi).tolist()
            values=s.to_numpy(float);codes=np.full(len(s),-1,dtype=int)
            for i,a in enumerate(atoms):codes[values==a]=i
            rest=codes<0;codes[rest]=len(atoms)+np.clip(np.searchsorted(edges,forward(values[rest]),side='right')-1,0,len(edges)-2)
            encoded[c]=codes;domain[c]=32
            inv[c]=dict(kind='bin',centers=centers,atoms=atoms,edges=edges.tolist(),transform='signed_log',integer=f['type']=='int',
                        rule='0/-1 atoms + 32-state signed-log; continuous extension for real-valued columns')
        else:
            edges=np.linspace(lo,hi,33);domain[c]=32
            encoded[c]=np.clip(np.searchsorted(edges,s.to_numpy(float),side='right')-1,0,31).astype('int64')
            inv[c]=dict(kind='bin',edges=edges.tolist(),centers=((edges[:-1]+edges[1:])/2).tolist(),integer=f['type']=='int')
    return encoded,domain,inv


def register_tabdiff(folder,frame,schema,name):
    folder.mkdir(parents=True,exist_ok=False)
    cols=schema['columns'];target=schema['target'];f=schema['fields'];reg=schema['task']=='regression'
    nums=[c for c in cols if f[c]['type']!='cat' and c!=target];cats=[c for c in cols if f[c]['type']=='cat' and c!=target]
    idxnum=[cols.index(c) for c in nums];idxcat=[cols.index(c) for c in cats]
    ordered=idxnum+idxcat+[cols.index(target)];mapping={str(old):new for new,old in enumerate(ordered)}
    ints=[c for c in nums if f[c]['type']=='int']
    # Official regression prep concatenates target BEFORE numerical features.
    int_wrt=[nums.index(c)+(1 if reg else 0) for c in ints]
    info=dict(name=name,task_type='regression' if reg else 'binclass',column_names=cols,num_col_idx=idxnum,cat_col_idx=idxcat,
        target_col_idx=[cols.index(target)],int_col_idx=[cols.index(c) for c in ints],int_columns=ints,int_col_idx_wrt_num=int_wrt,
        train_num=len(frame),test_num=len(frame),val_num=0,n_classes=None if reg else 2,idx_mapping=mapping,
        inverse_idx_mapping={v:int(k) for k,v in mapping.items()},idx_name_mapping={str(i):c for i,c in enumerate(cols)},
        internal_test_role='Train alias only; never benchmark Holdout/Test')
    save(folder/'info.json',info);save(folder/'schema.json',schema)
    arrays=dict(X_num=frame[nums].to_numpy(dtype=np.float32),X_cat=frame[cats].to_numpy(dtype=str),
                y=frame[[target]].to_numpy(dtype=np.float32 if reg else str))
    for key,value in arrays.items():
        np.save(folder/f'{key}_train.npy',value);(folder/f'{key}_test.npy').symlink_to(f'{key}_train.npy')


def public_frame(schema,n=128):
    rng=np.random.default_rng(114000);frame=pd.DataFrame()
    for c,f in schema['fields'].items():
        if f['type']=='cat':frame[c]=np.resize(np.array(f['categories'],dtype=str),n)
        else:
            values=rng.uniform(f['min'],f['max'],n)
            if f['type']=='int':values=np.rint(values)
            frame[c]=values
    return frame[schema['columns']]


def write_inputs(folder,schema,train,c0=False):
    folder.mkdir(parents=True,exist_ok=False)
    frame,domain,inv=encoding(train,schema,c0)
    train.to_csv(folder/'train.csv',index=False);frame.to_csv(folder/'train_discrete.csv',index=False)
    for name,value in [('schema',schema),('domain',domain),('inverse',inv)]:save(folder/f'{name}.json',value)
    pairs=[];excluded=[]
    for p in itertools.combinations(schema['columns'],2):
        item=dict(columns=list(p),weight=1.,cells=int(np.prod([domain[c] for c in p])))
        (pairs if item['cells']<=10000 else excluded).append(item)
    save(folder/'workload.json',dict(degree=2,pairs=pairs,excluded_pairs=excluded,max_cells=10000))
    assert all(frame[c].between(0,domain[c]-1).all() for c in frame)


def main():
    assert not MANIFEST.exists(), 'Already frozen; preparation may not change'
    cfg=dict(experiment='EXP-114',created_kst=now(),datasets=DATASETS,models=MODELS,seeds=[0,1,2],synthetic_n=SYNTHETIC_N,
        epsilon=1.,delta=1e-6,common_n=2000,common_n_draws=5,split_seed=42,source_profile='paper_aligned',
        aim=read(ROOT/'baseline/aim/config.json')['hyperparameters'],privpgd=read(ROOT/'baseline/privpgd/config.json')['hyperparameters'],
        tabpe=read(ROOT/'baseline/tabpe/config.json')['hyperparameters'],tabdiff=read(ROOT/'baseline/tabdiff/config.json')['hyperparameters'],
        tabpe_iterations={d:15 for d in DATASETS},c0_forced_pairs={d:[] for d in DATASETS},
        execution=dict(gpu=2,max_gpu_workers=12,max_cpu_generators=2,max_evaluators=2,min_gpu_free_mib=4096,min_ram_free_gib=24,
                       torch_memory_fraction=.22,gpu_worker_reservation_mib=11000,poll_seconds=15,dispatch_seconds=15,
                       no_automatic_private_retry=True,do_not_terminate_existing=True),
        extensions=['public codebook domains without artificial reserved categories',
          'Tab-PE real-valued predictors; regression joint synthesis with one public population and all epsilon/delta in evolution (no class-count query)',
          'C0 signed-log/atoms continuous extension, public 32 states; no new forced pairs',
          'classification v3.4 rules; continuous-target regression extension and numerical-only MIA support'],
        report_destination=str(REPORT),scope='75 generation jobs; TabDiff non-DP; new runs only')
    basep=read(ROOT/'진원규/EXP-103_v3_reevaluation/results/freeze/protocol_v3.0.json')
    cfg['evaluation_seeds']=basep['seeds'];cfg['rf_leaf_candidates']=basep['utility']['rf_leaf_candidates']
    cfg['xgboost']=read(ROOT/'results/exp027_aim_tabpe_warmstart/protocol.json')['evaluation']['xgboost']
    if PROTOCOL.exists():
        previous=read(PROTOCOL).copy();current=cfg.copy()
        previous.pop('created_kst');current.pop('created_kst')
        assert previous==current, 'Existing preparation protocol differs'
    else:save(PROTOCOL,cfg)
    for ds,schema in schemas().items():
        if (DATA/ds/'preparation.json').exists():
            print('Already prepared:',ds,flush=True)
            continue
        if ds=='bank_marketing':
            old=ROOT/'data/processed/exp022_dp_benchmark'/ds
            parts=[pd.read_csv(old/f'{r}.csv',dtype={c:str for c,f in schema['fields'].items() if f['type']=='cat'},keep_default_na=False) for r in ('train','holdout','test')]
            parts=[clean(f,schema)[0] for f in parts];quality=[]
            source=old/'train.csv';splitmeta=dict(reused_existing=True,source=str(old),source_sha256={r:sha(old/f'{r}.csv') for r in ('train','holdout','test')})
        else:
            sources={'shoppers':'data/raw/shoppers/online_shoppers_intention.csv','magic':'data/processed/magic/magic.csv',
                     'acs_mobility_ca':'data/processed/acs_mobility_ca_2018_1year/acs_mobility.csv',
                     'california_housing':'data/processed/california_housing/california_housing.csv'}
            source=ROOT/sources[ds];raw=pd.read_csv(source);frame,quality=clean(raw,schema)
            groups=pd.factorize(pd.MultiIndex.from_frame(frame),sort=False)[0]
            if schema['task']=='classification':
                folds=np.full(len(frame),-1,dtype=int)
                for k,(_,idx) in enumerate(StratifiedGroupKFold(10,shuffle=True,random_state=42).split(frame,frame[schema['target']],groups)):folds[idx]=k
                roles=np.where(folds<8,'train',np.where(folds==8,'holdout','test'))
            else:
                trainidx,other=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(frame,groups=groups))
                h,t=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=43).split(frame.iloc[other],groups=groups[other]))
                roles=np.full(len(frame),'train',dtype=object);roles[other[h]]='holdout';roles[other[t]]='test'
            parts=[frame.loc[roles==r].reset_index(drop=True) for r in ('train','holdout','test')]
            splitmeta=dict(reused_existing=False,source=str(source),source_sha256=sha(source))
            folder=RESULT/'split_manifests';folder.mkdir(exist_ok=True)
            pd.DataFrame(dict(raw_position=np.arange(len(frame)),group_id=groups,split=roles)).to_csv(folder/f'{ds}.csv',index=False)
        folder=DATA/ds
        write_inputs(folder,schema,parts[0])
        for r,part in zip(('holdout','test'),parts[1:]):part.to_csv(folder/f'{r}.csv',index=False)
        write_inputs(DATA/(ds+'_c0'),schema,parts[0],c0=True)
        register_tabdiff(DATA/(ds+'_tabdiff'),parts[0],schema,'exp114_'+ds)
        hashes=[set(pd.util.hash_pandas_object(f.astype(str),index=False)) for f in parts]
        assert not(hashes[0]&hashes[1] or hashes[0]&hashes[2] or hashes[1]&hashes[2]),ds
        save(folder/'preparation.json',dict(**splitmeta,prepared_kst=now(),shapes=[list(f.shape) for f in parts],quality=quality,
               overlap_records=0,reserved_domain_policy='Only documented real categories; missing numeric codes fixed in schema',
               classification_positive=schema['fields'][schema['target']].get('categories',[None,None])[-1]))
        public=public_frame(schema)
        write_inputs(RESULT/'public'/ds,schema,public)
        write_inputs(RESULT/'public'/(ds+'_c0'),schema,public,c0=True)
        register_tabdiff(RESULT/'public'/(ds+'_tabdiff'),public,schema,'exp114_public_'+ds)
        print(ds,[f.shape for f in parts],flush=True)
    save(RESULT/'preparation_complete.json',dict(status='passed',finished_kst=now(),overlap_records=0,private_generation_started=False))


if __name__=='__main__':main()
