"""Official KWay and PrivPGD math with an explicit independent noise source."""
import sys
import time
import random
import numpy as np
import pandas as pd
from idea4_exp037_common import ROOT,read_json,save_json,sha,now,protected_rng,guard_private_files
from run_exp022_generator import analytic_delta,decode

def run_initializer(folder,out,cfg,eps,delta,n,seed,public=False):
    sys.path.insert(0,str(ROOT/'third_party/private-pgd/src'))
    import torch
    from inference.dataset import Dataset
    from inference.domain import Domain
    from inference.privpgd.inference import AdvancedSlicedInference
    from mechanisms.kway import KWay
    from mechanisms.ektelo_matrix import Identity
    from mechanisms.privacy_calibrator import gaussian_mech
    torch.set_num_threads(cfg['execution']['threads'])
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    np.random.seed(seed);random.seed(seed)
    assert torch.cuda.is_available(),'GPU2 is required for PrivPGD reconstruction'
    domain=Domain.fromdict(read_json(folder/'domain.json'))
    schema=read_json(folder/'schema.json');inverse=read_json(folder/'inverse.json')
    workload=[tuple(p['columns']) for p in read_json(folder/'workload.json')['pairs']]
    noise_rng=protected_rng()
    class IndependentKWay(KWay):
        def run(self,data,engine,workload,records=None):
            sigma=float(gaussian_mech(self.epsilon,self.delta)['sigma']*np.sqrt(len(workload))*self.marginal_sensitivity)
            assert self.bounded is False and self.marginal_sensitivity==1.
            total=data.records if self.bounded else None
            measurements=[];payload={}
            for i,cl in enumerate(workload):
                Q=Identity(data.domain.size(cl));x=data.project(cl).datavector()
                y=x+noise_rng.normal(loc=0,scale=sigma,size=x.size)
                measurements.append((Q,y,sigma,cl));payload[f'm{i}']=y
            # Save only protected noisy answers; reconstruction can be replayed later.
            np.savez_compressed(out/'dp_measurements.npz',**payload)
            save_json(out/'measurement_status.json',dict(status='passed',finished_utc=now(),
                epsilon=eps,delta=delta,adjacency='add/remove',noise_sigma=sigma,
                marginal_l2_sensitivity=1.,joint_l2_sensitivity=float(np.sqrt(len(workload))),
                cliques=[list(c) for c in workload],private_noise_seed_saved=False,
                dp_measurements_sha256=sha(out/'dp_measurements.npz')))
            # Reconstruction receives measurements/domain only, no further raw reads.
            if not public:guard_private_files()
            est,loss=engine.estimate(measurements,total)
            return est.synthetic_data(records),loss
    mechanism=IndependentKWay(eps,delta,degree=2,bounded=False)
    sigma=float(gaussian_mech(eps,delta)['sigma']*np.sqrt(len(workload))*mechanism.marginal_sensitivity)
    mu=np.sqrt(len(workload))/sigma
    assert np.isfinite(sigma) and sigma>0 and analytic_delta(eps,mu)<=delta*(1+1e-6)
    accounting=dict(experiment='EXP-037',adjacency='add/remove',epsilon_total=eps,delta_total=delta,bounded=False,
        marginal_l2_sensitivity=1.,joint_l2_sensitivity=float(np.sqrt(len(workload))),noise_sigma=sigma,
        independent_gaussian_delta_at_epsilon=analytic_delta(eps,mu),workload_pairs=len(workload),output_n=n,
        private_train_total_passed_to_engine=False,device='cuda:0',
        accountant='Official RDP Gaussian calibration, sqrt(workload) sensitivity; analytic Gaussian cross-check',
        rng_policy='OS entropy measurement Generator independent of public reconstruction seed',
        private_noise_seed_saved=False,public_particle_seed=seed,raw_counts_saved=False)
    class AuditedInference(AdvancedSlicedInference):
        def estimate(self,measurements,total=None):
            assert total is None and len(measurements)==len(workload)
            assert all(np.isclose(m[2],sigma) for m in measurements)
            t=time.monotonic();result=super().estimate(measurements,total)
            accounting['inference_seconds']=time.monotonic()-t
            accounting['noisy_total_estimate']=float(self.total)
            assert np.isfinite(self.total),'Nonfinite noisy total'
            return result
    frame=pd.read_csv(folder/'train_discrete.csv')
    engine=AuditedInference(domain,hp=cfg['privpgd'].copy())
    synth,_=mechanism.run(Dataset(frame,domain),engine,workload,records=n)
    accounting['native_particle_rows']=len(synth.df)
    assert len(synth.df)==cfg['privpgd']['n_particles']
    ids=np.random.choice(len(synth.df),size=n,replace=n>len(synth.df))
    accounting['output_row_selection']='Uniform DP-particle postprocessing; replace only if N exceeds particle count'
    result=decode(synth.df.iloc[ids].reset_index(drop=True),schema,inverse)
    return result,accounting
