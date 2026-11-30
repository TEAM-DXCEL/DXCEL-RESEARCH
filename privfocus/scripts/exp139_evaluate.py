"""Table-identical EXP104 v3.4 / EXP114 evaluation, CPU, fresh non-DP attempts."""
import argparse, json, os, sys, time
from pathlib import Path
import exp139_common as C

def flat114(m):
    def get(*keys):
        v=m
        for k in keys:
            if not isinstance(v,dict):return None
            v=v.get(k)
        return v
    return dict(mia_full_max=get('mia_release','max_auc'),mia_cn_max=get('mia_common','max_auc'),
        mia_full_a2=get('mia_release','A2','tpr1_rand'),mia_cn_a2=get('mia_common','A2','tpr1_rand'),
        xgb_cn=get('utility_common','xgb','pr_auc'),rf_cn=get('utility_common','rf','pr_auc'),
        xgb_full=get('utility_full','xgb','pr_auc'),rf_full=get('utility_full','rf','pr_auc'),
        xgb_rmse=get('utility_common','xgb','rmse'),rf_rmse=get('utility_common','rf','rmse'),
        xgb_r2=get('utility_common','xgb','r2'),rf_r2=get('utility_common','rf','r2'),
        xgb_rmse_full=get('utility_full','xgb','rmse'),rf_rmse_full=get('utility_full','rf','rmse'),
        wsd1=get('official_wsd','wsd1'),wsd2=get('official_wsd','wsd2'),wsd3=get('official_wsd','wsd3'),
        spear=get('relations','spearman_error'),c2st_orig=get('c2st','original','mean'))

def diagnostics(ds,arm,rep,source,schema,synth,train,hold,out):
    # Bounded histogram diagnostics only; no expensive cross-clique PGM projections.
    import numpy as np
    from exp128_atoms import baseline_encode
    sy=baseline_encode(synth,schema,C.read(C.folder(ds)/'inverse.json'))
    tr=baseline_encode(train,schema,C.read(C.folder(ds)/'inverse.json'))
    ho=baseline_encode(hold,schema,C.read(C.folder(ds)/'inverse.json'))
    domain=C.read(C.folder(ds)/'domain.json');chosen=set();rows=[]
    for w in C.read(C.folder(ds)/'workload.json')['pairs']:
        q=tuple(w['columns']);shape=tuple(domain[c] for c in q)
        def histogram(frame):
            idx=np.ravel_multi_index(tuple(frame[c].to_numpy(int) for c in q),shape)
            y=np.bincount(idx,minlength=int(np.prod(shape))).astype(float);return y/y.sum()
        p=histogram(sy);a=histogram(tr);b=histogram(ho)
        rows.append(dict(columns=list(q),initially_selected=q in chosen,train_tvd=float(.5*np.abs(p-a).sum()),holdout_tvd=float(.5*np.abs(p-b).sum())))
    path=C.RESULT/'restricted_diagnostics'/ds/arm/f'rep{rep}';path.mkdir(parents=True,exist_ok=True)
    os.chmod(C.RESULT/'restricted_diagnostics',0o700)
    C.save(path/'all_pairs.json',dict(non_dp_internal_only=True,rows=rows))

def run(ds,arm,rep,attempt):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg=C.verify(evaluation=True);src=C.run_dir(ds,arm,rep);meta=C.read(src/'run_metadata.json')
    assert meta['status']=='passed' and meta['synthetic_sha256']==C.sha(src/'synthetic.csv')
    assert C.read(src/'accounting.json')['passed']
    source=C.folder(ds);assert meta['train_sha256']==C.sha(source/'train.csv')
    out=C.RESULT/'evaluation'/ds/arm/f'rep{rep}';work=out/'attempts'/f'attempt{attempt}'
    work.mkdir(parents=True,exist_ok=False);t=time.monotonic()
    import pandas as pd
    schema=C.read(source/'schema.json')
    def frame(path):
        return pd.read_csv(path,dtype={c:str for c,f in schema['fields'].items() if f['type']=='cat'},keep_default_na=False)[schema['columns']]
    sy=frame(src/'synthetic.csv')
    if ds in ('adult','default_credit'):
        import eval_v3
        ident=f'exp139_{ds}_{arm}_rep{rep}'
        manifest=work/'manifest.json'
        C.save(manifest,dict(outputs=[dict(id=ident,label=arm,dataset=ds,seed=rep,
            path=str(src/'synthetic.csv'),value_format='decoded',generation_metadata=str(src/'run_metadata.json'))]))
        dest=work/'v3'
        sys.argv=['eval_v3.py','--manifest',str(manifest),'--out',str(dest),
                  '--workers','1','--device','cpu','--no-reference']
        eval_v3.main()
        import eval_v3_runner as V
        res=C.read(dest/'runs'/ident/'result.json')
        assert all(x['status']=='passed' for x in res['steps'].values()),res['steps']
        flat=V.flat(res);C.save(out/'metric_source.json',dict(path=str(dest/'runs'/ident/'result.json'),engine='unchanged eval_v3'))
    else:
        from exp114_evaluate import metrics
        from sklearn import config_context
        ec=C.read(C.ROOT/'results/exp114_five_dataset_benchmark/protocol.json')
        tr,ho,te=[frame(source/f'{role}.csv') for role in ['train','holdout','test']]
        with config_context(working_memory=128):
            res=metrics(ds,sy,schema,tr,ho,te,ec,work)
        flat=flat114(res);C.save(out/'metrics.json',res)
        C.save(out/'metric_source.json',dict(path=str(out/'metrics.json'),engine='unchanged EXP114.metrics'))
    tr,ho=[frame(source/f'{role}.csv') for role in ['train','holdout']]
    diagnostics(ds,arm,rep,src,schema,sy,tr,ho,out)
    C.save(out/'flat_metrics.json',flat)
    C.save(out/'completion.json',dict(passed=True,finished_kst=C.now(),elapsed_seconds=time.monotonic()-t,
        source_synthetic_sha256=meta['synthetic_sha256'],attempt=attempt))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=C.DATASETS)
    p.add_argument('--arm',required=True,choices=C.ARMS);p.add_argument('--rep',required=True,type=int)
    p.add_argument('--attempt',type=int,default=0);a=p.parse_args();run(a.dataset,a.arm,a.rep,a.attempt)
