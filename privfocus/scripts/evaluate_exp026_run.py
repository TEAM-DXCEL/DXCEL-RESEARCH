"""EXP-026 CPU evaluation derived from frozen EXP-022; dedicated equal-size C2ST sampling."""
import argparse,json,time,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp,wasserstein_distance,spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,balanced_accuracy_score,accuracy_score,roc_curve
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier
from exp026_common import DATA,CONFIG,read_json,save_json,now,sha

def sample(frame,n,rng):
    return frame.iloc[np.sort(rng.choice(len(frame),size=min(n,len(frame)),replace=False))].reset_index(drop=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True);parser.add_argument('--run',required=True)
    args=parser.parse_args();run=Path(args.run);cfg=read_json(CONFIG);ecfg=cfg['evaluation'];rng=np.random.default_rng(ecfg['seed']);start=time.monotonic()
    save_json(run/'evaluation_status.json',dict(status='running',started_utc=now()))
    schema=read_json(DATA/args.dataset/'schema.json');target=schema['target'];fields=schema['fields']
    cats=[c for c,s in fields.items() if s['type']=='cat' and c!=target];nums=[c for c,s in fields.items() if s['type']!='cat'];features=[c for c in schema['columns'] if c!=target]
    dtypes={c:str for c,s in fields.items() if s['type']=='cat'}
    train=pd.read_csv(DATA/args.dataset/'train.csv',dtype=dtypes,keep_default_na=False)
    holdout=pd.read_csv(DATA/args.dataset/'holdout.csv',dtype=dtypes,keep_default_na=False)
    test=pd.read_csv(DATA/args.dataset/'test.csv',dtype=dtypes,keep_default_na=False)
    synth=pd.read_csv(run/'synthetic.csv',dtype=dtypes,keep_default_na=False)
    positive=fields[target]['categories'][1]
    marginal=[]
    for scope in ['all']+fields[target]['categories']:
        a=train if scope=='all' else train[train[target]==scope];b=synth if scope=='all' else synth[synth[target]==scope]
        for c,sp in fields.items():
            row=dict(scope=scope,column=c,real_rows=len(a),synthetic_rows=len(b))
            if not len(a) or not len(b):row.update(status='NA',reason='empty class',ks_complement=None,normalized_wasserstein=None,tvd=None)
            elif sp['type']=='cat':
                ra=a[c].value_counts(normalize=True).reindex(sp['categories'],fill_value=0)
                sb=b[c].value_counts(normalize=True).reindex(sp['categories'],fill_value=0)
                row.update(status='ok',tvd=float(np.abs(ra-sb).sum()/2),ks_complement=None,normalized_wasserstein=None)
            else:row.update(status='ok',ks_complement=float(1-ks_2samp(a[c],b[c]).statistic),
                normalized_wasserstein=float(wasserstein_distance(a[c],b[c])/(sp['max']-sp['min'])),tvd=None)
            marginal.append(row)
    pd.DataFrame(marginal).to_csv(run/'fidelity_marginal_classwise.csv',index=False)
    # Pairwise correlations cover numerical columns; categorical/quantitative joint bins share public edges.
    from prepare_exp022_data import encode
    a,_,_=encode(sample(train,ecfg['pair_evaluation_max_rows'],rng),schema,cfg['bin_count'])
    b,_,_=encode(sample(synth,ecfg['pair_evaluation_max_rows'],rng),schema,cfg['bin_count'])
    pair_rows=[]
    for item in read_json(DATA/args.dataset/'workload.json')['pairs']:
        cols=item['columns'];domain=item['domain_sizes']
        ar=np.bincount(a[cols[0]].to_numpy()*domain[1]+a[cols[1]].to_numpy(),minlength=item['cells'])/len(a)
        br=np.bincount(b[cols[0]].to_numpy()*domain[1]+b[cols[1]].to_numpy(),minlength=item['cells'])/len(b)
        pair_rows.append(dict(column_1=cols[0],column_2=cols[1],tvd=float(np.abs(ar-br).sum()/2),real_rows=len(a),synthetic_rows=len(b),public_evaluation_bins=True))
    pd.DataFrame(pair_rows).to_csv(run/'fidelity_pairs.csv',index=False)
    categories=[fields[c]['categories'] for c in cats]
    def classifier():
        transformer=ColumnTransformer([('cats',OneHotEncoder(categories=categories,handle_unknown='ignore'),cats),('nums','passthrough',nums)])
        return Pipeline([('input',transformer),('model',XGBClassifier(**ecfg['xgboost'],random_state=ecfg['seed'],eval_metric='logloss'))])
    utility=[]
    for name,fitting in [('TRTR',train),('TSTR',synth)]:
        y=(fitting[target]==positive).astype(int);yt=(test[target]==positive).astype(int)
        if y.nunique()<2 or yt.nunique()<2:
            utility.append(dict(setting=name,status='NA',reason='single-class train/test'));continue
        model=classifier();model.fit(fitting[features],y)
        scores=model.predict_proba(test[features])[:,1];pred=(scores>=.5).astype(int)
        utility.append(dict(setting=name,status='ok',pr_auc=float(average_precision_score(yt,scores)),roc_auc=float(roc_auc_score(yt,scores)),
            f1=float(f1_score(yt,pred,zero_division=0)),balanced_accuracy=float(balanced_accuracy_score(yt,pred)),accuracy=float(accuracy_score(yt,pred)),
            train_rows=len(fitting),test_rows=len(test),positive_class=positive))
    pd.DataFrame(utility).to_csv(run/'utility.csv',index=False)
    # Public-domain mixed distance: numerical range-normalized + categorical one-hot.
    allcat=[c for c,s in fields.items() if s['type']=='cat'];allnum=[c for c,s in fields.items() if s['type']!='cat']
    encoder=OneHotEncoder(categories=[fields[c]['categories'] for c in allcat],handle_unknown='ignore',sparse_output=False)
    encoder.fit(pd.DataFrame({c:[fields[c]['categories'][0]] for c in allcat}))
    def embed(f):
        numeric=np.column_stack([(f[c].to_numpy()-fields[c]['min'])/(fields[c]['max']-fields[c]['min']) for c in allnum])
        return np.column_stack([numeric,encoder.transform(f[allcat])/np.sqrt(2)]).astype('float32')
    members=sample(train,ecfg['distance_query_n_per_group'],rng);nonmembers=sample(holdout,len(members),rng)
    references=sample(synth,ecfg['distance_reference_n'],rng)
    nn=NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=4).fit(embed(references))
    query=pd.concat([members,nonmembers],ignore_index=True);dist=nn.kneighbors(embed(query),return_distance=True)[0][:,0]
    truth=np.r_[np.ones(len(members),dtype=int),np.zeros(len(nonmembers),dtype=int)]
    privacy=[]
    for scope in ['all']+fields[target]['categories']:
        mask=np.ones(len(query),dtype=bool) if scope=='all' else query[target].to_numpy()==scope
        y=truth[mask];score=-dist[mask]
        row=dict(scope=scope,member_rows=int(y.sum()),nonmember_rows=int((1-y).sum()),synthetic_reference_rows=len(references),
            attack='nearest-synthetic mixed distance, target included, public-domain scaling',holdout_only=True)
        if len(np.unique(y))<2:row.update(status='NA',reason='one membership class absent')
        else:
            fpr,tpr,_=roc_curve(y,score);aucs=[];localrng=np.random.default_rng(ecfg['seed'])
            for _ in range(ecfg['bootstrap_repeats']):
                idx=localrng.integers(0,len(y),len(y))
                if len(np.unique(y[idx]))==2:aucs.append(roc_auc_score(y[idx],score[idx]))
            row.update(status='ok',auc=float(roc_auc_score(y,score)),auc_ci_low=float(np.quantile(aucs,.025)),auc_ci_high=float(np.quantile(aucs,.975)),
              tpr_at_fpr_1pct=float(tpr[fpr<=.01].max()),tpr_at_fpr_5pct=float(tpr[fpr<=.05].max()))
        privacy.append(row)
    pd.DataFrame(privacy).to_csv(run/'privacy_mia.csv',index=False)
    # Equal-sized real references for a transparent DCR Train/Holdout comparison.
    nref=min(len(train),len(holdout),ecfg['distance_reference_n']);ta=sample(train,nref,rng);ha=sample(holdout,nref,rng);sq=sample(synth,2000,rng)
    nd=[]
    for real in [ta,ha]:nd.append(NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=4).fit(embed(real)).kneighbors(embed(sq))[0][:,0])
    train_keys=set(pd.MultiIndex.from_frame(train).to_list());hold_keys=set(pd.MultiIndex.from_frame(holdout).to_list());sk=pd.MultiIndex.from_frame(synth).to_list()
    dcr=dict(reference_rows_each=nref,synthetic_query_rows=len(sq),median_distance_to_train=float(np.median(nd[0])),
      median_distance_to_holdout=float(np.median(nd[1])),fraction_closer_to_train=float(np.mean(nd[0]<nd[1])),
      exact_match_to_train_rate=sum(k in train_keys for k in sk)/len(sk),exact_match_to_holdout_rate=sum(k in hold_keys for k in sk)/len(sk),
      interpretation='Descriptive distance diagnostic; not a proof of DP and not SDMetrics proprietary normalization')
    save_json(run/'privacy_dcr_exact_match.json',dcr)
    # C2ST on a balanced fixed-size sample, using exactly the same utility classifier settings.
    nc=min(ecfg['c2st_n_per_group'],len(train),len(synth));crng=np.random.default_rng(ecfg['seed']);ca=sample(train,nc,crng);cb=sample(synth,nc,crng);cf=pd.concat([ca,cb],ignore_index=True);cy=np.r_[np.zeros(len(ca),dtype=int),np.ones(len(cb),dtype=int)]
    cp=cross_val_predict(classifier(),cf[features],cy,cv=StratifiedKFold(3,shuffle=True,random_state=ecfg['seed']),method='predict_proba',n_jobs=1)[:,1]
    save_json(run/'fidelity_c2st.json',dict(roc_auc=float(roc_auc_score(cy,cp)),real_rows=len(ca),synthetic_rows=len(cb),target_included=False,folds=3))
    save_json(run/'evaluation_summary.json',dict(dataset=args.dataset,finished_utc=now(),elapsed_seconds=time.monotonic()-start,
      utility=utility,privacy_mia=privacy,dcr=dcr,pair_tvd_mean=float(np.mean([p['tvd'] for p in pair_rows])),
      c2st_auc=float(roc_auc_score(cy,cp)),synthetic_sha256=sha(run/'synthetic.csv'),evaluation_script_sha256=sha(__file__),
      metrics_release_dp=False,seed=ecfg['seed']))
    save_json(run/'evaluation_status.json',dict(status='passed',finished_utc=now(),elapsed_seconds=time.monotonic()-start))

if __name__=='__main__':main()
