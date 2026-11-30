"""Model worker. Public fixtures and private runs use identical algorithm paths."""
import argparse
import copy
import gc
import os
import random
import resource
import sys
import time
import traceback
import numpy as np
import pandas as pd
from exp114_common import *


def decode(discrete,schema,inverse,integer_c0=False):
    result=pd.DataFrame()
    for c in schema['columns']:
        info=inverse[c];ids=discrete[c].to_numpy(dtype=int)
        if info['kind']=='cat':result[c]=np.asarray(info['values'],dtype=object)[ids]
        elif info['kind']=='integer':result[c]=ids+info['min']
        else:
            values=np.asarray(info['centers'])[ids]
            if integer_c0 and schema['fields'][c]['type']=='int':values=np.rint(values).clip(schema['fields'][c]['min'],schema['fields'][c]['max'])
            result[c]=values
    return result[schema['columns']]


def integrity(frame,schema,n):
    assert frame.shape==(n,len(schema['columns'])),(frame.shape,n)
    assert list(frame.columns)==schema['columns']
    details={}
    for c,f in schema['fields'].items():
        if f['type']=='cat':
            assert frame[c].notna().all()
            assert set(frame[c].astype(str))<=set(f['categories']),(c,frame[c].unique().tolist())
        else:
            v=frame[c].to_numpy(float);assert np.isfinite(v).all(),c
            tol=1e-5*max(1,abs(f['min']),abs(f['max']))
            assert v.min()>=f['min']-tol and v.max()<=f['max']+tol,(c,v.min(),v.max())
            details[c]=dict(min=float(v.min()),max=float(v.max()))
    # A collapsed valid target is recorded, not repaired or silently retrained.
    return dict(passed=True,rows=n,columns=len(frame.columns),numeric=details,
                target_unique=int(frame[schema['target']].nunique()),schema_valid=True)


def tabpe(folder,cfg,n,prng,out,public=False):
    sys.path.insert(0,str(ROOT/'third_party/DPSDA'))
    import torch
    from pe.data import Data
    from pe.data.tabular.tabular_csv import TabularColumnType as T
    from pe.constant.data import (TABULAR_DATA_COLUMN_NAME as TAB,LABEL_ID_COLUMN_NAME as LABEL,
        VARIATION_API_FOLD_ID_COLUMN_NAME as FOLD,CLEAN_HISTOGRAM_COLUMN_NAME as CLEAN,DP_HISTOGRAM_COLUMN_NAME as DP)
    from pe.runner import PE
    from pe.population import PEPopulation,CompositePopulation
    from pe.api import TabularAPI
    from pe.embedding import TabularEmbedding
    from pe.histogram import NearestNeighbors
    from pe.dp import Gaussian
    from pe.dp.gaussian import get_noise_multiplier,compute_epsilon
    from run_exp022_generator import count_noise_sigma,allocate_classes,batched_exact_search,analytic_delta
    s=read(folder/'schema.json');fields=s['fields'];target=s['target'];reg=s['task']=='regression'
    frame=pd.read_csv(folder/'train.csv',dtype={c:str for c,f in fields.items() if f['type']=='cat'},keep_default_na=False)
    features=[c for c in s['columns'] if reg or c!=target]
    cats=[c for c in features if fields[c]['type']=='cat'];nums=[c for c in features if fields[c]['type']!='cat']
    features=cats+nums
    labels=['all_records'] if reg else fields[target]['categories']
    metadata=dict(label_columns=[] if reg else [target],label_info=[dict(name=v,column_values={} if reg else {target:v}) for v in labels],
                  cat_columns=cats,int_columns=[],float_columns=nums,feature_columns=features)
    label_ids=np.zeros(len(frame),int) if reg else frame[target].map({v:i for i,v in enumerate(labels)}).to_numpy(int)
    data=Data(pd.DataFrame({TAB:frame[features].values.tolist(),LABEL:label_ids}),metadata=metadata)
    info={c:dict(type=T.CATEGORICAL,categories=fields[c]['categories']) if c in cats else
          dict(type=T.FLOAT,min=fields[c]['min'],max=fields[c]['max']) for c in features}
    hp=cfg['tabpe'];eps=cfg['epsilon'];delta=cfg['delta'];steps=hp['iterations']
    if reg:
        ec=dc=0.;ee=eps;de=delta;allocation=np.array([n]);noisy=None;sigma=None
    else:
        ec=eps*hp['count_epsilon_fraction'];dc=delta*hp['count_delta_fraction'];ee=eps-ec;de=delta-dc
        sigma=count_noise_sigma(ec,dc)
        counts=np.array([(frame[target]==v).sum() for v in labels],float)
        noisy=counts+prng.normal(0,sigma,len(labels));allocation=allocate_classes(noisy,n,hp['count_smoothing'])
        assert analytic_delta(ec,1/sigma)<=dc*(1+1e-6)
    class SecretGaussian(Gaussian):
        def add_noise(self,syn_data):
            syn_data.data_frame[DP]=syn_data.data_frame[CLEAN]+prng.normal(0.,self._noise_multiplier,len(syn_data.data_frame))
            return syn_data
    class Progress:
        def __call__(self,syn):
            save(out/'progress.json',dict(iteration=int(syn.metadata.iteration),iterations=steps,updated_kst=now()))
            return []
    api=TabularAPI(info,mutation_rate_init=hp['mutation_rate_init'],mutation_rate_final=hp['mutation_rate_final'],
        decay_type='polynomial',gamma=hp['gamma'],num_iterations=steps)
    hist=NearestNeighbors(embedding=TabularEmbedding(info,cat_weight=hp['cat_weight']),mode='l2',lookahead_degree=0,backend='torch',num_nearest_neighbors=1)
    hist._search=batched_exact_search
    sampling=min(hp['sampling_iterations'],steps-1)
    p1=PEPopulation(api,initial_variation_api_fold=0,next_variation_api_fold=1,keep_selected=False,selection_mode='sample',histogram_threshold=0)
    p2=PEPopulation(api,initial_variation_api_fold=hp['variation_degree'],next_variation_api_fold=hp['variation_degree'],keep_selected=True,selection_mode='rank')
    pop=CompositePopulation([p1]*(sampling+1)+[p2]*(steps-sampling))
    noise=get_noise_multiplier(ee,steps,de)
    runner=PE(priv_data=data,population=pop,histogram=hist,dp=SecretGaussian(),callbacks=[Progress()],loggers=[])
    synthetic=runner.run(num_samples_schedule=[n]*(steps+1),epsilon=ee,delta=de,
        fraction_per_label_id=allocation.tolist(),checkpoint_path=None,save_checkpoint=False)
    synthetic.data_frame=synthetic.data_frame.loc[synthetic.data_frame[FOLD]==-1].copy()
    result=pd.DataFrame(synthetic.data_frame[TAB].tolist(),columns=features)
    if not reg:result[target]=np.asarray(labels)[synthetic.data_frame[LABEL].to_numpy(int)]
    recovered=compute_epsilon(noise,steps,de)
    assert recovered+ec<=eps+1e-6 and dc+de<=delta*(1+1e-9)
    assert abs(runner._dp._noise_multiplier-noise)<1e-8
    expected=(0 if reg else 1)+steps*len(labels)
    assert prng.calls['normal']==expected,(prng.calls,expected)
    return result[s['columns']],dict(formal_dp=True,adjacency='add/remove',epsilon_total=eps,delta_total=delta,
        epsilon_count=ec,delta_count=dc,epsilon_evolution=ee,delta_evolution=de,
        evolution_steps=steps,evolution_noise_multiplier=float(noise),recovered_epsilon_evolution=float(recovered),
        epsilon_composition=float(ec+recovered),delta_composition=dc+de,
        public_class_domain=labels,class_allocation=allocation.tolist(),noisy_class_counts=None if reg else noisy.tolist(),
        count_noise_sigma=sigma,dp_rng_calls=prng.calls,expected_normal_calls=expected,
        dp_rng='OS-entropy SecretRNG independent of public seed; seed/state not stored',
        regression_rule='single public population; continuous target jointly synthesized; no count query; full budget to evolution' if reg else None,
        output_n=n,privacy_composition='parallel fixed target classes conditional on DP count output' if not reg else 'one population sequential evolution')


def clear_jax_per_fit():
    import jax
    from mbi import estimation
    original=estimation.MirrorDescent.estimate
    def estimate(self,*args,**kw):
        value=original(self,*args,**kw);jax.clear_caches();gc.collect();return value
    estimate._exp102_clear=True
    estimation.MirrorDescent.estimate=estimate


def aim_model(folder,cfg,n,prng,out,c0=False):
    sys.path.insert(0,str(ROOT/'third_party/aim-reference-exp022/mechanisms'))
    clear_jax_per_fit()
    import jax
    from mbi import Domain,Dataset
    from cdp2adp import cdp_eps
    s=read(folder/'schema.json');inv=read(folder/'inverse.json')
    if not c0:
        import run_exp022_generator as legacy
        from exp102_baseline_secret_rng import run_aim_secret
        legacy.decode=decode
        result,acc=run_aim_secret(folder,cfg,cfg['epsilon'],n,prng)
        assert cdp_eps(acc['rho_budget'],cfg['delta'])<=cfg['epsilon']+1e-8
        assert prng.calls['normal']>=len(s['columns']) and prng.calls['choice']>0
    else:
        from aim_multires_exp068 import MultiResolutionAIM
        hp={k:cfg['aim'][k] for k in ('max_model_size','max_iters','rounds')}
        mech=MultiResolutionAIM(cfg['epsilon'],cfg['delta'],prng=prng,fields=s['fields'],inverse=inv,multires=False,triples=[],forced=[],**hp)
        frame=pd.read_csv(folder/'train_discrete.csv');domain=Domain.fromdict(read(folder/'domain.json'))
        work=[(tuple(p['columns']),p['weight']) for p in read(folder/'workload.json')['pairs']]
        _,synth=mech.run(Dataset(frame.to_dict('list'),domain),work,n,
            lambda v:save(out/'generation_progress.json',dict(v,updated_kst=now())))
        result=decode(pd.DataFrame(synth.to_dict()),s,inv,integer_c0=True)
        acc=dict(mech.audit,formal_dp=True,epsilon_total=cfg['epsilon'],delta_total=cfg['delta'],
                 dp_rng_calls=prng.calls,backend=[str(d) for d in jax.devices()],output_n=n)
        assert acc['rho_used']<=acc['rho_budget']*(1+1e-10)
        assert cdp_eps(acc['rho_budget'],cfg['delta'])<=cfg['epsilon']+1e-8
        assert prng.calls['normal']==len(acc['initial_cliques'])+acc['rounds']
        assert prng.calls['choice']==acc['rounds']
        np.savez_compressed(out/'dp_measurements.npz',**{f'y{i:04d}':r['noisy'] for i,r in enumerate(mech.measurements_saved)})
        save(out/'measurement_metadata.json',[{k:v for k,v in r.items() if k!='noisy'} for r in mech.measurements_saved])
        save(out/'round_audit.json',mech.round_audit)
    return result,acc


def tabdiff(folder,cfg,n,seed,out,public=False):
    from run_exp067_tabdiff import build,LocalLogger,seed_all
    from types import SimpleNamespace
    import pickle
    import torch
    device=torch.device('cuda:0')
    hp=copy.deepcopy(cfg['tabdiff']);seed_all(seed,torch)
    torch,Trainer,data,info,model,hp=build(folder,hp,device)
    ckpt=out/'checkpoints';ckpt.mkdir()
    save(out/'effective_model_config.json',hp)
    with (ckpt/'config.pkl').open('wb') as f:pickle.dump(hp,f)
    loader=torch.utils.data.DataLoader(data,batch_size=hp['train']['main']['batch_size'],shuffle=True,num_workers=0)
    trainer=Trainer(model,loader,data,None,SimpleNamespace(info=info,real_data_size=len(data)),LocalLogger(out,hp['train']['main']['steps']),
        **hp['train']['main'],sample_batch_size=hp['sample']['batch_size'],model_save_path=str(ckpt),result_save_path=str(out/'official_diagnostics'),device=device)
    trainer.run_loop();assert trainer.curr_epoch==hp['train']['main']['steps']
    if public:
        # Public smoke validates serialization/inverse with the same trained model; private runs use official best EMA.
        path=ckpt/'public_model_2.pt'
        torch.save(dict(denoise_fn=model._denoise_fn.state_dict(),num_schedule=model.num_schedule.state_dict(),cat_schedule=model.cat_schedule.state_dict()),path)
    else:
        paths=list(ckpt.glob('best_ema_model_*.pt'));assert len(paths)==1;path=paths[0]
    save(out/'training_status.json',dict(status='passed',completed_epochs=trainer.curr_epoch,checkpoint=str(path),checkpoint_sha256=sha(path)))
    del trainer,loader,model;gc.collect();torch.cuda.empty_cache()
    seed_all(seed+670000,torch)
    torch,Trainer,data,info,model,hp=build(folder,hp,device)
    sampler=Trainer(model,None,data,None,SimpleNamespace(info=info,real_data_size=len(data)),LocalLogger(out,hp['train']['main']['steps']),
        **hp['train']['main'],sample_batch_size=hp['sample']['batch_size'],model_save_path=None,result_save_path=None,device=device,ckpt_path=str(path))
    frame=sampler.sample_synthetic(n,keep_nan_samples=True,ema=False)
    return frame,dict(formal_dp=False,epsilon_total=None,delta_total=None,checkpoint_sha256=sha(path),sampling_seed=seed+670000,output_n=n)


def run(a):
    cfg=read(PROTOCOL);model=a.model;ds=a.dataset
    public=a.public;scale=a.scale
    if not public:verify(generation=True)
    folder=(RESULT/'public' if public else DATA)/(ds+('_c0' if model=='c0' else '_tabdiff' if model=='tabdiff' else ''))
    if public and scale:folder=RESULT/'public_scale'/(ds+('_c0' if model=='c0' else '_tabdiff' if model=='tabdiff' else ''))
    schema=read(folder/'schema.json')
    out=Path(a.out) if a.out else run_dir(ds,model,a.seed)
    out.mkdir(parents=True,exist_ok=False)
    n=cfg['synthetic_n'][ds] if not public or scale else 64
    if public:
        cfg=copy.deepcopy(cfg);cfg['aim'].update(max_iters=5,max_model_size=1)
        cfg['privpgd'].update(iters=2,iters_proj=2)
        if not scale:cfg['privpgd'].update(n_particles=128,num_projections_proj=5)
        cfg['tabpe']['iterations']=3;cfg['tabdiff']['train']['main'].update(steps=2,check_val_every=3)
    else:cfg['tabpe']['iterations']=cfg['tabpe_iterations'][ds]
    meta=dict(status='running',experiment='EXP-114',dataset=ds,model=model,seed=a.seed,public_fixture=public,
              scale_fixture=scale,started_kst=now(),pid=os.getpid(),gpu=None if model in ('aim','c0') else 2,
              formal_dp=model!='tabdiff' and not public,epsilon=None if model=='tabdiff' else cfg['epsilon'],delta=None if model=='tabdiff' else cfg['delta'],
              train_sha256=sha(folder/('X_num_train.npy' if model=='tabdiff' else 'train_discrete.csv' if model in ('aim','c0','privpgd') else 'train.csv')),
              protocol_sha256=sha(PROTOCOL),holdout_read=False,test_read=False,dp_rng_state_saved=False)
    save(out/'run_metadata.json',meta)
    guard_generation(public=public)
    np.random.seed(a.seed);random.seed(a.seed)
    started=time.monotonic()
    try:
        if model not in ('aim','c0'):
            import torch
            assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2' and torch.cuda.is_available()
            torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(cfg['execution']['torch_memory_fraction'])
        else:assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
        from exp102_baseline_secret_rng import SecretRNG
        if not public:
            with (out/'private_access_started.json').open('x') as f:
                json.dump(dict(started_kst=now(),formal_dp=model!='tabdiff',automatic_retry=False,
                               epsilon=meta['epsilon'],delta=meta['delta']),f)
        if model=='tabpe':frame,acc=tabpe(folder,cfg,n,SecretRNG(),out,public)
        elif model in ('aim','c0'):frame,acc=aim_model(folder,cfg,n,SecretRNG(),out,model=='c0')
        elif model=='privpgd':
            import idea4_exp037_privpgd as priv
            priv.decode=decode
            frame,acc=priv.run_initializer(folder,out,dict(cfg,execution=dict(threads=2)),cfg['epsilon'],cfg['delta'],n,a.seed,public=public)
        else:frame,acc=tabdiff(folder,cfg,n,a.seed,out,public)
        check=integrity(frame,schema,n)
        frame.to_csv(out/'synthetic.csv',index=False);save(out/'integrity.json',check);save(out/'accounting.json',acc)
        if model not in ('aim','c0'):meta['peak_cuda_mib']=torch.cuda.max_memory_allocated()/1024**2
        meta.update(status='passed',output_n=len(frame),synthetic_sha256=sha(out/'synthetic.csv'),accounting_sha256=sha(out/'accounting.json'))
    except BaseException as exc:
        meta.update(status='failed',error=repr(exc));traceback.print_exc();raise
    finally:
        meta.update(finished_kst=now(),elapsed_seconds=time.monotonic()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        save(out/'run_metadata.json',meta)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--dataset',choices=DATASETS,required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--public',action='store_true');p.add_argument('--scale',action='store_true');p.add_argument('--out')
    run(p.parse_args())
