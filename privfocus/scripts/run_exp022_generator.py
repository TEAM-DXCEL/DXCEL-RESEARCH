"""Official generation adapters. No Holdout/Test access; fixed public domain only."""
import argparse,json,os,sys,time,random,threading,traceback,resource,subprocess,logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr
from exp022_common import ROOT,RESULT,DATA,CONFIG,save_json,read_json,sha,now

def analytic_delta(epsilon,mu):
    if mu<=0:return 0.
    return float(ndtr(mu/2-epsilon/mu)-np.exp(epsilon)*ndtr(-mu/2-epsilon/mu))

def count_noise_sigma(epsilon,delta):
    # Unit L2 sensitivity under add/remove; analytic Gaussian privacy curve.
    return float(brentq(lambda sigma:analytic_delta(epsilon,1/sigma)-delta,1e-5,1e7,xtol=1e-9))

def decode(discrete,schema,inverse):
    out=pd.DataFrame()
    for c,sp in schema['fields'].items():
        info=inverse[c];ids=np.asarray(discrete[c],dtype=int)
        if info['kind']=='cat':out[c]=np.asarray(info['values'],dtype=object)[ids]
        elif info['kind']=='integer':out[c]=ids+info['min']
        else:out[c]=np.rint(np.asarray(info['centers'])[ids]).clip(sp['min'],sp['max']).astype('int64')
    return out[schema['columns']]

def integrity(frame,schema,n):
    errors=[]
    if len(frame)!=n:errors.append(f'row count {len(frame)} != {n}')
    if list(frame.columns)!=schema['columns']:errors.append('column order/schema mismatch')
    for c,sp in schema['fields'].items():
        if c not in frame:continue
        s=frame[c]
        if s.isna().any():errors.append(c+': missing output')
        if sp['type']=='cat':
            if not s.astype(str).isin(sp['categories']).all():errors.append(c+': invalid category')
        else:
            v=pd.to_numeric(s,errors='coerce')
            if not np.isfinite(v).all() or not v.between(sp['min'],sp['max']).all():errors.append(c+': invalid numeric domain')
    return dict(passed=not errors,errors=errors,rows=len(frame),columns=len(frame.columns),
        target_classes={str(k):int(v) for k,v in frame[schema['target']].value_counts().items()},
        exact_duplicate_excess=int(frame.duplicated().sum()))

def run_aim(folder,out,cfg,eps,n,seed,unit):
    sys.path.insert(0,str(ROOT/'third_party/aim-reference-exp022/mechanisms'))
    from aim import AIM
    from mbi import Domain,Dataset
    import jax
    frame=pd.read_csv(folder/'train_discrete.csv')
    if unit:frame=frame.iloc[:128]
    domain=Domain.fromdict(read_json(folder/'domain.json'))
    workload=[(tuple(p['columns']),p['weight']) for p in read_json(folder/'workload.json')['pairs']]
    if unit:
        cols=[frame.columns[0],frame.columns[1],read_json(folder/'schema.json')['target']]
        frame=frame[cols];domain=domain.project(cols)
        workload=[(pair,weight) for pair,weight in workload if set(pair)<=set(cols)]
    hp=cfg['aim'];mech=AIM(eps,cfg['delta'],prng=np.random,max_model_size=1 if unit else hp['max_model_size'],
                         max_iters=5 if unit else hp['max_iters'],rounds=hp['rounds'])
    assert mech.bounded is False
    # Reference warm-start branch mutates potentials; do not run alternative implementation.
    model,synth=mech.run(Dataset(frame.to_dict('list'),domain),workload,num_synth_rows=n)
    frame=pd.DataFrame(synth.to_dict())
    accounting=dict(adjacency='add/remove',epsilon_total=eps,delta_total=cfg['delta'],
        rho_budget=float(mech.rho),bounded=mech.bounded,backend=[str(d) for d in jax.devices()],
        output_n=n,workload_pairs=len(workload),public_workload=True,
        accountant='reference cdp2adp conversion and adaptive rho accounting; budget log audited by supervisor')
    schema=read_json(folder/'schema.json');inverse=read_json(folder/'inverse.json')
    if unit:
        # Non-tested attributes use a public domain value solely for output contract checks.
        for c in schema['columns']:
            if c not in frame:frame[c]=0
    return decode(frame,schema,inverse),accounting

def run_privpgd(folder,out,cfg,eps,n,seed,unit):
    sys.path.insert(0,str(ROOT/'third_party/private-pgd/src'))
    import torch
    from inference.dataset import Dataset
    from inference.domain import Domain
    from inference.privpgd.inference import AdvancedSlicedInference
    from mechanisms.kway import KWay
    from mechanisms.privacy_calibrator import gaussian_mech
    torch.set_num_threads(cfg['execution']['threads']);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    frame=pd.read_csv(folder/'train_discrete.csv')
    if unit:frame=frame.iloc[:128]
    domain=Domain.fromdict(read_json(folder/'domain.json'));workload=[tuple(p['columns']) for p in read_json(folder/'workload.json')['pairs']]
    if unit:workload=workload[:3]
    hp=cfg['privpgd'].copy()
    if unit:hp.update(iters=2,iters_proj=2,num_projections_proj=5,n_particles=128)
    mechanism=KWay(eps,cfg['delta'],degree=2,bounded=False)
    sigma=float(gaussian_mech(eps,cfg['delta'])['sigma']*np.sqrt(len(workload))*mechanism.marginal_sensitivity)
    mu=np.sqrt(len(workload))/sigma
    assert mechanism.marginal_sensitivity==1. and analytic_delta(eps,mu)<=cfg['delta']*(1+1e-6)
    accounting=dict(adjacency='add/remove',epsilon_total=eps,delta_total=cfg['delta'],bounded=False,
        marginal_l2_sensitivity=1.,joint_l2_sensitivity=float(np.sqrt(len(workload))),noise_sigma=sigma,
        independent_gaussian_delta_at_epsilon=analytic_delta(eps,mu),workload_pairs=len(workload),
        output_n=n,private_train_total_passed_to_engine=False,device='cuda:0' if torch.cuda.is_available() else 'cpu',
        accountant='official RDP Gaussian calibration with sqrt(workload) joint sensitivity; independent analytic Gaussian bound cross-check')
    class AuditedInference(AdvancedSlicedInference):
        def estimate(self,measurements,total=None):
            assert total is None,'Private Train count leaked to reconstruction'
            assert len(measurements)==len(workload)
            assert all(np.isclose(m[2],sigma) for m in measurements),'Actual noise mismatch'
            t=time.monotonic();result=super().estimate(measurements,total)
            accounting['inference_seconds']=time.monotonic()-t
            accounting['noisy_total_estimate']=float(self.total)
            return result
    engine=AuditedInference(domain,hp=hp)
    synth,_=mechanism.run(Dataset(frame,domain),engine,workload,records=n)
    # Official particle model returns every particle despite the records argument.
    # Uniform postprocessing uses only the DP reconstruction and public output N.
    accounting['native_particle_rows']=len(synth.df)
    ids=np.random.choice(len(synth.df),size=n,replace=n>len(synth.df))
    synth.df=synth.df.iloc[ids].reset_index(drop=True)
    accounting['output_row_selection']='uniform DP-particle postprocessing; replacement only if output N exceeds particles'
    return decode(synth.df,read_json(folder/'schema.json'),read_json(folder/'inverse.json')),accounting

def batched_exact_search(syn_embedding,priv_embedding,num_nearest_neighbors,mode):
    """Preserve official torch.cdist/topk algorithm; bound the private-query batch RAM."""
    import torch
    if mode.lower()!='l2':raise ValueError(mode)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    syn=torch.as_tensor(syn_embedding,dtype=torch.float32,device=device)
    distances=[];indices=[]
    for start in range(0,len(priv_embedding),512):
        private=torch.as_tensor(priv_embedding[start:start+512],dtype=torch.float32,device=device)
        ds=torch.cdist(private,syn,p=2)
        ds,ids=torch.topk(ds,k=num_nearest_neighbors,dim=1,largest=False)
        distances.append(ds.cpu().numpy());indices.append(ids.cpu().numpy())
    return np.concatenate(distances),np.concatenate(indices)

def allocate_classes(noisy,n,smoothing=1.):
    count=np.maximum(noisy,0)+smoothing;p=count/count.sum()
    # Public reserve guarantees all declared classes have an output row even with negative noise.
    scaled=p*(n-len(p));allocation=np.floor(scaled).astype(int)+1
    order=np.argsort(-(scaled-np.floor(scaled)),kind='stable')
    allocation[order[:n-int(allocation.sum())]]+=1
    assert allocation.sum()==n and (allocation>0).all()
    return allocation

def run_tabpe(folder,out,cfg,eps,n,seed,unit):
    sys.path.insert(0,str(ROOT/'third_party/DPSDA'))
    import torch
    from pe.data import Data
    from pe.data.tabular.tabular_csv import TabularColumnType
    from pe.constant.data import LABEL_ID_COLUMN_NAME,TABULAR_DATA_COLUMN_NAME,VARIATION_API_FOLD_ID_COLUMN_NAME
    from pe.runner import PE
    from pe.population import PEPopulation,CompositePopulation
    from pe.api import TabularAPI
    from pe.embedding import TabularEmbedding
    from pe.histogram import NearestNeighbors
    from pe.dp.gaussian import get_noise_multiplier,compute_epsilon
    torch.set_num_threads(cfg['execution']['threads']);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    schema=read_json(folder/'schema.json');target=schema['target'];fields=schema['fields']
    frame=pd.read_csv(folder/'train.csv',dtype={c:str for c,s in fields.items() if s['type']=='cat'},keep_default_na=False)
    if unit:frame=frame.iloc[:128]
    labels=fields[target]['categories'];features=[c for c in schema['columns'] if c!=target]
    cat=[c for c in features if fields[c]['type']=='cat'];ints=[c for c in features if fields[c]['type']=='int'];features=cat+ints
    label_info=[dict(name=f'{target}: {c}',column_values={target:c}) for c in labels]
    data=Data(pd.DataFrame({TABULAR_DATA_COLUMN_NAME:frame[features].values.tolist(),
       LABEL_ID_COLUMN_NAME:frame[target].map({c:i for i,c in enumerate(labels)}).to_numpy()}),
       metadata=dict(label_columns=[target],label_info=label_info,cat_columns=cat,int_columns=ints,float_columns=[],feature_columns=features))
    info={c:dict(type=TabularColumnType.CATEGORICAL,categories=fields[c]['categories']) if c in cat else
            dict(type=TabularColumnType.INTEGER,min=fields[c]['min'],max=fields[c]['max']) for c in features}
    hp=cfg['tabpe'];eps_count=eps*hp['count_epsilon_fraction'];eps_evo=eps-eps_count
    delta_count=cfg['delta']*hp['count_delta_fraction'];delta_evo=cfg['delta']-delta_count
    sigma=count_noise_sigma(eps_count,delta_count)
    counts=np.array([(frame[target]==c).sum() for c in labels],dtype=float)
    noisy=counts+np.random.normal(0,sigma,len(labels));allocation=allocate_classes(noisy,n,hp['count_smoothing'])
    # The only fractions passed to PE are DP-derived. Never trigger its exact private fraction fallback.
    iterations=3 if unit else hp['iterations'];sampling=min(hp['sampling_iterations'],iterations-1)
    noise=get_noise_multiplier(eps_evo,iterations,delta_evo)
    recovered=compute_epsilon(noise,iterations,delta_evo)
    assert recovered<=eps_evo+1e-6
    api=TabularAPI(info,mutation_rate_init=hp['mutation_rate_init'],mutation_rate_final=hp['mutation_rate_final'],
      decay_type='polynomial',gamma=hp['gamma'],num_iterations=iterations)
    embedding=TabularEmbedding(info,cat_weight=hp['cat_weight'])
    histogram=NearestNeighbors(embedding=embedding,mode='l2',lookahead_degree=0,backend='torch',num_nearest_neighbors=1)
    histogram._search=batched_exact_search
    p1=PEPopulation(api,initial_variation_api_fold=0,next_variation_api_fold=1,keep_selected=False,selection_mode='sample',histogram_threshold=0)
    p2=PEPopulation(api,initial_variation_api_fold=3,next_variation_api_fold=3,keep_selected=True,selection_mode='rank')
    population=CompositePopulation([p1]*(sampling+1)+[p2]*(iterations-sampling))
    runner=PE(priv_data=data,population=population,histogram=histogram,callbacks=[],loggers=[])
    synthetic=runner.run(num_samples_schedule=[n]*(iterations+1),epsilon=eps_evo,delta=delta_evo,
       fraction_per_label_id=allocation.tolist(),checkpoint_path=None,save_checkpoint=False)
    # Follow official example's evaluation filter: selected population, not next-step variations.
    synthetic.data_frame=synthetic.data_frame.loc[synthetic.data_frame[VARIATION_API_FOLD_ID_COLUMN_NAME]==-1].copy()
    result=pd.DataFrame(synthetic.data_frame[TABULAR_DATA_COLUMN_NAME].tolist(),columns=features)
    ids=synthetic.data_frame[LABEL_ID_COLUMN_NAME].to_numpy(dtype=int);result[target]=np.asarray(labels)[ids]
    accounting=dict(adjacency='add/remove',epsilon_total=eps,delta_total=cfg['delta'],epsilon_count=eps_count,
      epsilon_evolution=eps_evo,delta_count=delta_count,delta_evolution=delta_evo,class_count_sensitivity=1.,
      count_noise_sigma=sigma,noisy_class_counts=noisy.tolist(),class_allocation=allocation.tolist(),
      public_class_domain=labels,raw_class_counts_saved=False,exact_class_fraction_fallback=False,
      evolution_steps=iterations,evolution_noise_multiplier=float(noise),recovered_epsilon_evolution=float(recovered),
      epsilon_composition=eps_count+float(recovered),delta_composition=delta_count+delta_evo,
      class_evolution_composition='parallel across fixed public target classes, conditional on previous DP count output',
      output_n=n,domain_from_private_train=False,device='cuda:0' if torch.cuda.is_available() else 'cpu')
    return result[schema['columns']],accounting

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True);parser.add_argument('--model',choices=['aim','privpgd','tabpe'],required=True)
    parser.add_argument('--epsilon',type=float,default=3);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--phase',choices=['unit','smoke','main'],required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'run_metadata.json').exists():raise RuntimeError('Refusing to overwrite run metadata')
    cfg=read_json(CONFIG);folder=DATA/args.dataset;schema=read_json(folder/'schema.json');unit=args.phase=='unit'
    n=64 if unit else cfg['synthetic_n'][args.dataset]
    np.random.seed(args.seed);random.seed(args.seed)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s %(levelname)s %(message)s')
    meta=dict(dataset=args.dataset,model=args.model,phase=args.phase,epsilon=args.epsilon,seed=args.seed,
       started_utc=now(),status='running',pid=os.getpid(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
       protocol_sha256=sha(CONFIG),schema_sha256=sha(folder/'schema.json'),workload_sha256=sha(folder/'workload.json'),
       train_sha256=sha(folder/'train.csv'),script_sha256=sha(__file__),python=sys.version,unit=unit,
       elapsed_seconds=0.,generated_rows=0)
    meta['diagnostic_release_dp']=False
    meta['release_scope']='Synthetic CSV only; native logs, preparation/evaluation statistics and resource diagnostics are internal non-DP artifacts'
    save_json(out/'run_metadata.json',meta);start=time.monotonic();stop=threading.Event()
    def heartbeat():
        while not stop.wait(30):
            meta['elapsed_seconds']=time.monotonic()-start;meta['heartbeat_utc']=now()
            meta['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
            save_json(out/'progress.json',meta)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    try:
        result,accounting=globals()['run_'+args.model](folder,out,cfg,args.epsilon,n,args.seed,unit)
        check=integrity(result,schema,n);save_json(out/'integrity.json',check);save_json(out/'accounting.json',accounting)
        if not check['passed']:raise RuntimeError(check['errors'])
        result.to_csv(out/'synthetic.csv',index=False)
        meta.update(status='passed',generated_rows=len(result),synthetic_sha256=sha(out/'synthetic.csv'))
    except BaseException as exc:
        meta.update(status='failed',error=repr(exc));traceback.print_exc();raise
    finally:
        stop.set();thread.join(timeout=2);meta.update(finished_utc=now(),elapsed_seconds=time.monotonic()-start,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        try:
            import torch
            if torch.cuda.is_initialized():meta['peak_torch_cuda_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
        except ImportError:pass
        save_json(out/'run_metadata.json',meta);save_json(out/'progress.json',meta)
        print(json.dumps(meta,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
