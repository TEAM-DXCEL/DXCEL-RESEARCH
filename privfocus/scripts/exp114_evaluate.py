"""v3.4 metric rules on new registrations, with a documented regression extension."""
import argparse
import itertools
import math
import os
import sys
import time
import traceback
import numpy as np
import pandas as pd
from exp114_common import *

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(ROOT/'진원규/EXP-103_v3_reevaluation/scripts'))
import exp099_common as C
import exp103_common as X
X.ROOT=ROOT
import exp103_official_wsd as W
from sklearn import config_context
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from xgboost import XGBRegressor


def read_frame(path,schema):
    return pd.read_csv(path,dtype={c:str for c,f in schema['fields'].items() if f['type']=='cat'},keep_default_na=False)[schema['columns']]


def embedding(frame,schema,ecdfs=None):
    cats,nums=C.columns(schema);fields=schema['fields'];pieces=[]
    if nums:
        pieces.append(np.column_stack([ecdfs[c](frame[c]) if ecdfs else
            (frame[c].to_numpy(float)-fields[c]['min'])/(fields[c]['max']-fields[c]['min']) for c in nums]))
    if cats:
        enc=OneHotEncoder(categories=[fields[c]['categories'] for c in cats],handle_unknown='ignore',sparse_output=False)
        enc.fit(pd.DataFrame({c:[fields[c]['categories'][0]] for c in cats}))
        pieces.append(enc.transform(frame[cats])/np.sqrt(2))
    return np.column_stack(pieces).astype('float32')


# The frozen attack equations remain unchanged; only empty-categorical embedding is generalized.
C.embed_public=lambda frame,schema:embedding(frame,schema)
C.embed_rank=lambda frame,schema,ecdfs:embedding(frame,schema,ecdfs)


def predictors(schema):
    return [c for c in schema['columns'] if c!=schema['target']]


def regression_model(schema,kind,cfg,leaf=1):
    features=predictors(schema);fields=schema['fields'];cats=[c for c in features if fields[c]['type']=='cat'];nums=[c for c in features if fields[c]['type']!='cat']
    parts=[]
    if cats:parts.append(('cat',OneHotEncoder(categories=[fields[c]['categories'] for c in cats],handle_unknown='ignore',sparse_output=False),cats))
    if nums:parts.append(('num','passthrough',nums))
    model=XGBRegressor(**dict(cfg['xgboost'],n_jobs=1),random_state=42,objective='reg:squarederror') if kind=='xgb' else RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1,min_samples_leaf=leaf)
    return Pipeline([('input',ColumnTransformer(parts)),('model',model)])


def regression_leaf(learn,schema,cfg):
    cols=predictors(schema);groups=C.profile_keys(learn,cols)
    if len(np.unique(groups))<3:return dict(status='cv_unavailable',chosen_leaf=1)
    folds=list(GroupKFold(3).split(learn,groups=groups));scores={}
    for leaf in cfg['rf_leaf_candidates']:
        vals=[]
        for a,b in folds:
            model=regression_model(schema,'rf',cfg,leaf)
            model.fit(learn.iloc[a][cols],learn.iloc[a][schema['target']].to_numpy(float))
            pred=model.predict(learn.iloc[b][cols]);vals.append(float(np.sqrt(mean_squared_error(learn.iloc[b][schema['target']],pred))))
        scores[leaf]=float(np.mean(vals))
    best=min(scores.values());leaf=max(k for k,v in scores.items() if math.isclose(v,best,abs_tol=1e-12,rel_tol=0))
    return dict(status='ok',chosen_leaf=leaf,group_folds=3,cv_rmse=scores)


def utility(learn,test,schema,cfg):
    cols=predictors(schema);target=schema['target'];reg=schema['task']=='regression';result={};predictions={}
    if not reg and learn[target].nunique()<2:
        return dict(status='not_computable',reason='Synthetic target has a single class; no repair/retry'),{}
    # Leaf selection receives the learning set only; Test is never used to choose a model.
    selection=regression_leaf(learn,schema,cfg) if reg else X.rf_select_blocked(learn,schema,cfg['rf_leaf_candidates'],cfg['evaluation_seeds']['rf_cv'])
    leaf=selection.get('chosen_leaf',1)
    for kind in ('xgb','rf'):
        if reg:
            model=regression_model(schema,kind,cfg,leaf)
            model.fit(learn[cols],learn[target].to_numpy(float));pred=model.predict(test[cols]);truth=test[target].to_numpy(float)
            result[kind]=dict(rmse=float(np.sqrt(mean_squared_error(truth,pred))),mae=float(mean_absolute_error(truth,pred)),r2=float(r2_score(truth,pred)))
        else:
            model=X.xgb_model(schema,cfg['xgboost'],42,1) if kind=='xgb' else C.rf_model(schema,leaf,1)
            pred,ap,roc=X.fit_predict(model,learn,test,schema)
            result[kind]=dict(pr_auc=ap,roc_auc=roc)
        predictions[kind]=pred
    result.update(status='passed',rf_selection=selection,training_n=len(learn))
    return result,predictions


def averaged(draws):
    good=[d for d in draws if d.get('status')=='passed']
    if len(good)!=len(draws):return dict(status='not_computable',draws=draws)
    out=dict(status='passed',draws=draws)
    for model in ('xgb','rf'):
        out[model]={k:float(np.mean([d[model][k] for d in good])) for k in good[0][model]}
    return out


def official_wsd(train,synth,schema,public=False):
    cls=W.official_class();cats,nums=C.columns(schema);target=schema['target'];reg=schema['task']=='regression'
    n=min(1000,len(train),len(synth));out={}
    for degree in (1,2,3):
        obj=cls.__new__(cls);obj._degree=degree;obj._num_samples=n;obj._seed=42
        obj._cat_columns=[c for c in cats if c!=target];obj._label_columns=[] if reg else [target]
        obj._int_columns=[];obj._float_columns=list(nums)
        obj._feature_columns=obj._cat_columns+obj._float_columns
        cols=obj._feature_columns+obj._label_columns
        private=train.sample(frac=1,random_state=42).iloc[:n].reset_index(drop=True)[cols]
        out[f'wsd{degree}']=float(obj._compute_wsd(synth[cols].reset_index(drop=True),private))
    return out


def rank_views(schema):
    rng=np.random.default_rng(990700);cols=schema['columns'];views={}
    for degree in (1,2,3,5):
        combos=list(itertools.combinations(cols,degree))
        if degree>1 and len(combos)>20:combos=[combos[i] for i in sorted(rng.choice(len(combos),20,replace=False))]
        views[degree]=combos
    return views


def metrics(ds,synth,schema,train,hold,test,cfg,out,reference=False,public=False):
    from exp114_generate import integrity
    integrity(synth,schema,len(synth))
    seeds=cfg['evaluation_seeds'];start=time.monotonic();res=dict(dataset=ds,task=schema['task'],rows=len(synth),started_kst=now(),reference=reference)
    predictions={}
    def checkpoint(stage):
        save(out/'progress.json',dict(stage=stage,updated_kst=now(),elapsed_seconds=time.monotonic()-start))
    checkpoint('Utility full N')
    res['utility_full'],pr=utility(synth,test,schema,cfg)
    predictions.update({f'full_{k}':v for k,v in pr.items()})
    checkpoint('Utility common N')
    N=min(cfg['common_n'],len(synth))
    indices=X.common_draws(len(synth),N,seeds['real_baseline'] if reference else seeds['common_n'],cfg['common_n_draws'])
    draws=[];index_arrays={}
    for i,idx in enumerate(indices):
        idx=np.arange(len(synth)) if idx is None or isinstance(idx,str) else idx
        index_arrays[f'draw{i}']=idx
        v,pred=utility(synth.iloc[idx].reset_index(drop=True),test,schema,cfg);draws.append(v)
        predictions.update({f'common{i}_{k}':v for k,v in pred.items()})
    res['utility_common']=averaged(draws)
    np.savez_compressed(out/'common_n_indices.npz',**index_arrays)
    np.savez_compressed(out/'test_predictions.npz',**predictions)
    checkpoint('Official WSD')
    res['official_wsd']=official_wsd(train,hold if reference else synth,schema,public)
    res['relations']=C.spearman_error(train,hold if reference else synth,C.columns(schema)[1])
    checkpoint('Rank WSD')
    reps=[]
    for seed in seeds['wd_repeats'][:1 if public else 15]:
        value=C.wd_once(train,hold if reference else synth,schema,ds,min(2000,len(train),len(hold if reference else synth)),seed,'rank',C.rank_reference(train,schema),views=rank_views(schema))
        reps.append({k:value[k] for k in ('wd1','wd2','wd3','wd5')})
    res['rank_wd']={k:float(np.mean([r[k] for r in reps])) for k in reps[0]}
    if not reference:
        checkpoint('MIA release and common N')
        q=C.fixed_queries(train,hold,schema,seeds)
        with config_context(working_memory=256):
            scores,truth,fold=C.attack_scores(synth,q,schema,n_jobs=1)
            res['mia_release']=C.attack_metrics(scores,truth)
            np.savez_compressed(out/'mia_query_scores.npz',truth=truth,fold=fold,member_index=q['member_index'],**scores)
            mia=[]
            for idx in index_arrays.values():
                scores,truth,_=C.attack_scores(synth.iloc[idx].reset_index(drop=True),q,schema,n_jobs=1)
                mia.append(C.attack_metrics(scores,truth))
        res['mia_common']={a:{k:float(np.mean([v[a][k] for v in mia])) for k in ('auc','tpr1_det','tpr1_rand')} for a in ('A1','A2','A3')}
        res['mia_common']['max_auc']=float(np.mean([v['max_auc'] for v in mia]))
        checkpoint('C2ST reference metrics')
        cats,nums=C.columns(schema)
        variants=dict(original=predictors(schema),categorical=[c for c in cats if c!=schema['target']],numeric=[c for c in nums if c!=schema['target']])
        res['c2st']={}
        for key,cols in variants.items():
            if not cols:res['c2st'][key]=None;continue
            vals=[X.c2st_v3(train,synth,schema,cfg['xgboost'],seed,cols) for seed in seeds['c2st'][:1 if public else 5]]
            res['c2st'][key]=dict(mean=float(np.mean(vals)),values=vals)
    res.update(finished_kst=now(),elapsed_seconds=time.monotonic()-start,status='passed')
    save(out/'metrics.json',res)
    return res


def run(a):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg=read(PROTOCOL);ds=a.dataset
    if a.public:
        from exp114_prepare import public_frame
        s=read(DATA/ds/'schema.json');train=public_frame(s,160);hold=public_frame(s,64);test=public_frame(s,64)
        synth=public_frame(s,96);cfg=dict(cfg,common_n=32,common_n_draws=1,rf_leaf_candidates=[1,2])
        cfg['xgboost']=dict(cfg['xgboost'],n_estimators=3)
        out=RESULT/'preflight'/('metrics_'+ds);out.mkdir(parents=True,exist_ok=False)
        with config_context(working_memory=128):metrics(ds,synth,s,train,hold,test,cfg,out,public=True)
        return
    verify()
    folder=DATA/ds;s=read(folder/'schema.json')
    train,hold,test=[read_frame(folder/f'{role}.csv',s) for role in ('train','holdout','test')]
    reference=a.reference
    out=RESULT/'evaluation'/(ds+'/reference' if reference else f'{ds}/{a.model}/seed{a.seed}')
    out.mkdir(parents=True,exist_ok=False)
    try:
        if reference:synth=train
        else:
            source=run_dir(ds,a.model,a.seed);meta=read(source/'run_metadata.json')
            assert meta['status']=='passed' and meta['protocol_sha256']==sha(PROTOCOL)
            assert meta['synthetic_sha256']==sha(source/'synthetic.csv')
            inputfolder=DATA/(ds+('_c0' if a.model=='c0' else '_tabdiff' if a.model=='tabdiff' else ''))
            trainpath=inputfolder/('X_num_train.npy' if a.model=='tabdiff' else 'train_discrete.csv' if a.model in ('aim','privpgd','c0') else 'train.csv')
            assert meta['train_sha256']==sha(trainpath)
            synth=read_frame(source/'synthetic.csv',s)
        res=metrics(ds,synth,s,train,hold,test,cfg,out,reference)
        res.update(model='real' if reference else a.model,seed=None if reference else a.seed,protocol_sha256=sha(PROTOCOL),
                   synthetic_sha256=None if reference else meta['synthetic_sha256'])
        save(out/'metrics.json',res)
        print('EVALUATED',ds,'real' if reference else a.model,a.seed,flush=True)
    except BaseException as exc:
        save(out/'error.json',dict(status='failed',error=repr(exc),traceback=traceback.format_exc(),finished_kst=now()))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--model',choices=MODELS)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--reference',action='store_true');p.add_argument('--public',action='store_true')
    run(p.parse_args())
