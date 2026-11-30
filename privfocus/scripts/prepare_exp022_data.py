"""Prepare a new isolated benchmark; retain raw and previous experiments unchanged."""
import sys,json,itertools,csv,gc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from exp022_common import ROOT,RESULT,DATA,CONFIG,save_json,sha,now,protocol,schema_for,codebook

def read_raw(dataset):
    raw=ROOT/'data/raw'/dataset
    if dataset=='adult':
        cols=['age','workclass','fnlwgt','education','education-num','marital-status','occupation','relationship','race','sex','capital-gain','capital-loss','hours-per-week','native-country','income']
        paths=[raw/'adult.data',raw/'adult.test'];frames=[pd.read_csv(p,names=cols,dtype=str,keep_default_na=False,comment='|') for p in paths]
    elif dataset=='default_credit':
        sys.path.append('/home/youngseok3/.conda/envs/tabdiff/lib/python3.10/site-packages')
        paths=[next(raw.glob('*.xls'))];frames=[pd.read_excel(paths[0],header=1,engine='xlrd')]
    elif dataset=='census_income_kdd':
        cols=list(codebook(raw/'census-income.names'))+['income'];paths=[raw/'census-income.data',raw/'census-income.test']
        frames=[pd.read_csv(p,names=cols,dtype=str,keep_default_na=False) for p in paths]
    else:
        paths=[raw/'bank-full.csv'];frames=[pd.read_csv(paths[0],sep=';',dtype=str,keep_default_na=False)]
    provenance=[f'{p.name}:{i+1}' for p,f in zip(paths,frames) for i in range(len(f))]
    return pd.concat(frames,ignore_index=True),paths,provenance

def encode(frame,schema,bins=32):
    encoded=pd.DataFrame(index=frame.index);domain={};inverse={}
    for col,sp in schema['fields'].items():
        s=frame[col]
        if sp['type']=='cat':
            vals=sp['categories'];encoded[col]=s.map({v:i for i,v in enumerate(vals)}).astype('int64')
            domain[col]=len(vals);inverse[col]=dict(kind='cat',values=vals)
        else:
            lo,hi=sp['min'],sp['max'];size=hi-lo+1
            if size<=bins:
                encoded[col]=s.astype('int64')-lo;domain[col]=size;inverse[col]=dict(kind='integer',min=lo,max=hi)
            else:
                edges=np.linspace(lo,hi,bins+1)
                encoded[col]=np.clip(np.searchsorted(edges,s.to_numpy(),side='right')-1,0,bins-1).astype('int64')
                domain[col]=bins;inverse[col]=dict(kind='bin',edges=edges.tolist(),centers=((edges[:-1]+edges[1:])/2).tolist(),integer=True)
    return encoded,domain,inverse

def prepare():
    RESULT.mkdir(parents=True,exist_ok=True)
    if CONFIG.exists():raise RuntimeError('Existing protocol: refusing overwrite')
    cfg=protocol();save_json(CONFIG,cfg)
    summaries=[]
    for dataset in cfg['benchmark_n']:
        folder=DATA/dataset;folder.mkdir(parents=True,exist_ok=False)
        schema=schema_for(dataset);frame,paths,rowids=read_raw(dataset)
        before={str(p.relative_to(ROOT)):sha(p) for p in paths}
        frame=frame[schema['columns']].copy();preclip=frame.copy();quality=[]
        for col,sp in schema['fields'].items():
            if sp['type']=='cat':
                s=frame[col].astype(str).str.strip()
                if dataset=='adult' and col==schema['target']:s=s.str.removesuffix('.')
                s=s.replace({'?':schema['missing_value'],'':schema['missing_value']})
                unseen=~s.isin(sp['categories'])
                if col==schema['target'] and unseen.any():raise ValueError(f'Invalid target {dataset}: {s[unseen].unique()}')
                quality.append(dict(column=col,unknown_mapped=int(unseen.sum()),clipped_low=0,clipped_high=0))
                s=s.mask(unseen,schema['unknown_value']);frame[col]=s;preclip[col]=s
            else:
                s=pd.to_numeric(frame[col],errors='raise')
                if s.isna().any():raise ValueError('Numeric missing outside declared domain: '+col)
                preclip[col]=s.astype('int64')
                quality.append(dict(column=col,unknown_mapped=0,clipped_low=int((s<sp['min']).sum()),clipped_high=int((s>sp['max']).sum())))
                frame[col]=s.clip(sp['min'],sp['max']).astype('int64')
        # Include common clipping in record identity: no identical generator record crosses splits.
        groups=pd.factorize(pd.MultiIndex.from_frame(frame),sort=False)[0]
        folds=np.full(len(frame),-1,dtype=int)
        splitter=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=cfg['split_seed'])
        for f,(_,indices) in enumerate(splitter.split(frame,frame[schema['target']],groups)):folds[indices]=f
        roles=np.where(folds<8,'train',np.where(folds==8,'holdout','test'))
        selected=[];rng=np.random.default_rng(cfg['split_seed'])
        for role,n in [('train',40000),('holdout',5000),('test',5000)]:
            indices=np.flatnonzero(roles==role)
            if dataset=='census_income_kdd':indices=np.sort(rng.choice(indices,size=n,replace=False))
            selected.extend(indices.tolist())
        selected=np.array(sorted(selected));manifest=pd.DataFrame(dict(source_row_id=np.array(rowids)[selected],raw_position=selected,
          group_id=groups[selected],split=roles[selected],target=frame.iloc[selected][schema['target']].to_numpy()))
        manifest.to_csv(folder/'split_manifest.csv',index=False)
        # Full Census split provenance is preserved for later expansion, without executing expansion.
        if dataset=='census_income_kdd':pd.DataFrame(dict(source_row_id=rowids,raw_position=np.arange(len(frame)),group_id=groups,split=roles)).to_csv(folder/'full_split_manifest.csv',index=False)
        _,domain,inverse=encode(frame.iloc[:0],schema,cfg['bin_count'])
        public_pairs=[];excluded=[]
        for pair in itertools.combinations(schema['columns'],2):
            item=dict(columns=list(pair),weight=1.,domain_sizes=[domain[c] for c in pair],cells=int(np.prod([domain[c] for c in pair])))
            (public_pairs if item['cells']<=cfg['aim']['max_cells'] else excluded).append(item)
        save_json(folder/'schema.json',schema);save_json(folder/'domain.json',domain);save_json(folder/'inverse.json',inverse)
        save_json(folder/'workload.json',dict(degree=2,max_cells=cfg['aim']['max_cells'],pairs=public_pairs,excluded_pairs=excluded,
            candidate_column_pairs_identical_for_aim_and_privpgd=True,weights='uniform 1',source='public schema only'))
        pd.DataFrame(quality).to_csv(folder/'preparation_quality.csv',index=False)
        splitmeta={};group_sets={}
        for role in ['train','holdout','test']:
            inds=selected[roles[selected]==role];df=frame.iloc[inds].reset_index(drop=True)
            df.to_csv(folder/f'{role}.csv',index=False);disc,_,_=encode(df,schema,cfg['bin_count']);disc.to_csv(folder/f'{role}_discrete.csv',index=False)
            group_sets[role]=set(groups[inds]);splitmeta[role]=dict(rows=len(df),classes=df[schema['target']].value_counts().to_dict(),sha256=sha(folder/f'{role}.csv'))
        assert not(group_sets['train']&group_sets['holdout'] or group_sets['train']&group_sets['test'] or group_sets['holdout']&group_sets['test'])
        for p in paths:assert sha(p)==before[str(p.relative_to(ROOT))]
        summary=dict(dataset=dataset,prepared_utc=now(),raw_rows=len(frame),selected_rows=len(selected),columns=len(frame.columns),target=schema['target'],
            exact_duplicate_excess=len(frame)-len(np.unique(groups)),splits=splitmeta,synthetic_n=cfg['synthetic_n'][dataset],
            pairs=len(public_pairs),excluded_pairs=len(excluded),source_sha256=before,raw_unchanged=True,
            domain_provenance='Categorical codebooks + explicit researcher policy numerical bounds; no Train fits',
            preprocessing_metrics_are_not_dp_releases=True)
        save_json(folder/'preparation_metadata.json',summary);summaries.append(summary)
        print(json.dumps(summary,ensure_ascii=False),flush=True);del frame,preclip;gc.collect()
    save_json(RESULT/'preparation_summary.json',summaries)
    return summaries

if __name__=='__main__':prepare()
