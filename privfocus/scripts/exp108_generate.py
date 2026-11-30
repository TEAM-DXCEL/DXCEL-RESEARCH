"""Unmodified EXP-068 C0 mechanism with arm-specific initial forced pairs.

Only the initial pair list changes. Query debit hooks journal costs conservatively
before each private operation; the scientific run method is inherited unchanged.
"""
import argparse
import os
import sys
import time
import traceback
import numpy as np
import pandas as pd
from exp108_common import *
from aim_multires_exp068 import MultiResolutionAIM
from mbi import Domain, Dataset
from run_exp022_generator import decode, integrity

def install_guard():
    def guard(event, args):
        if event=='open' and isinstance(args[0], (str, bytes, os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve()
            if p.suffix.lower() in ('.csv','.parquet','.npz') and 'data' in p.parts and p != DATA/'train_discrete.csv':
                raise RuntimeError('Generator input forbidden: ' + str(p))
    sys.addaudithook(guard)

class JournaledAIM(MultiResolutionAIM):
    def __init__(self, *args, debit=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.costs=[]
        self.debit=debit

    def charge(self, kind, rho, **details):
        event=dict(operation=kind, rho=float(rho), **details)
        total=sum(v['rho'] for v in self.costs)+rho
        if total>self.rho*(1+1e-10):
            raise RuntimeError('Privacy budget exceeded before query')
        self.costs.append(event)
        if self.debit:
            self.debit(dict(events=self.costs, rho_debited_upper_bound=float(total),
                rho_budget=float(self.rho), updated_kst=now(), private_seed_or_counts_saved=False))

    def gaussian_noise(self, sigma, size):
        self.charge('gaussian_histogram', .5/sigma**2, sigma=float(sigma), cells=int(size))
        return super().gaussian_noise(sigma,size)

    def exponential_mechanism(self, qualities, epsilon, sensitivity=1., base_measure=None):
        self.charge('exponential_selection', epsilon**2/8, epsilon=float(epsilon), sensitivity=float(sensitivity))
        return super().exponential_mechanism(qualities,epsilon,sensitivity,base_measure)

def build(condition, schema, inverse, prng, hp, debit=None, forced_override=None):
    return JournaledAIM(1.,1e-6,prng=prng,fields=schema['fields'],inverse=inverse,
        multires=False,triples=[],forced=forced(condition) if forced_override is None else forced_override,
        debit=debit,**hp)

def check_ledger(mech, expected_initial):
    n=len(mech.audit['initial_cliques'])
    assert n==expected_initial
    rounds=mech.round_audit
    expected=mech.audit['initial_rho']+sum(x['selection_rho']+x['measurement_rho'] for x in rounds)
    measured=sum(.5/m['stddev']**2 for m in mech.measurements_saved)
    recomputed=measured+sum(x['selection_rho'] for x in rounds)
    debited=sum(x['rho'] for x in mech.costs)
    assert len(mech.measurements_saved)==n+len(rounds)
    assert len(mech.costs)==n+2*len(rounds)
    assert abs(mech.audit['rho_used']-recomputed)<1e-12
    assert abs(expected-recomputed)<1e-12 and abs(debited-recomputed)<1e-12
    assert abs(recomputed-mech.rho)<1e-11*mech.rho and not mech.bounded
    return dict(rho_recomputed=float(recomputed),rho_budget=float(mech.rho),
        initial_queries=n,measurement_queries=len(mech.measurements_saved),selection_queries=len(rounds),
        initial_rho=mech.audit['initial_rho'],passed=True)

def validate_initialized_gpu(after, gpu):
    """After a proven GPU operation following an idle check, exactly one
    compute client on that UUID must be ours. NVML PIDs are host PIDs on this
    server; comparing them to container os.getpid() incorrectly rejects us.
    """
    selected=next(d for d in after['devices'] if d['index']==gpu)
    owners=[row for row in after['processes'] if row[0]==selected['uuid']]
    if len(owners)!=1:
        raise RuntimeError('Selected GPU does not have exactly our one initialized compute client')
    owner_pid=int(owners[0][1])
    if any(int(row[1])!=owner_pid for row in after['same_user_processes']):
        raise RuntimeError('Other same-user GPU process detected')
    return owner_pid

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--condition',choices=list(EXTRA),required=True)
    ap.add_argument('--rep',type=int,choices=range(3),required=True)
    ap.add_argument('--gpu',type=int,required=True)
    a=ap.parse_args()
    install_guard()
    p=verify(generation=True)
    assert p['approved_for_private_run'] and p['gpu_max']==1
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(a.gpu)
    snap=snapshot()
    if snap['same_user_processes'] or not any(d['index']==a.gpu and d['idle'] for d in snap['devices']):
        print('GPU_OCCUPIED_BEFORE_PRIVATE_START',flush=True)
        return 75
    import jax
    devices=jax.devices()
    assert len(devices)==1 and devices[0].platform=='gpu',devices
    # Verify backend and compile a harmless public operation before private start.
    import jax.numpy as jnp
    assert float(jnp.sum(jnp.arange(4)).block_until_ready())==6.
    # Recheck after backend initialization; only this process may occupy the GPU.
    after=snapshot()
    try:
        host_gpu_pid=validate_initialized_gpu(after,a.gpu)
    except RuntimeError as error:
        print('GPU_OCCUPIED_BEFORE_PRIVATE_START',str(error),flush=True)
        return 75
    folder=run_dir(a.condition,a.rep)
    folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'private_started.json'
    with marker.open('x') as f:
        import json
        json.dump(dict(started_kst=now(),condition=a.condition,rep=a.rep,protocol_sha256=sha(PROTOCOL)),f)
    start=time.monotonic()
    meta=dict(experiment='EXP-108',status='running',condition=a.condition,rep=a.rep,seed=a.rep,
        started_kst=now(),physical_gpu=a.gpu,nvml_host_gpu_pid=host_gpu_pid,backend=[str(d) for d in devices],
        epsilon=1.,delta=1e-6,train_sha256=sha(DATA/'train_discrete.csv'),
        train_input=str(DATA/'train_discrete.csv'),private_rng_seed_or_state_saved=False,
        protocol_sha256=sha(PROTOCOL),automatic_retry=False)
    save(folder/'run_metadata.json',meta)
    try:
        from exp102_baseline_secret_rng import SecretRNG
        schema,inverse=read(DATA/'schema.json'),read(DATA/'inverse.json')
        domain=Domain.fromdict(read(DATA/'domain.json'))
        workload=[(tuple(w['columns']),w['weight']) for w in read(DATA/'workload.json')['pairs']]
        frame=pd.read_csv(DATA/'train_discrete.csv')
        np.random.seed(680000+a.rep)
        rng=SecretRNG()
        mech=build(a.condition,schema,inverse,rng,p['aim'],
            debit=lambda v:save(folder/'privacy_journal.json',v))
        _,synth=mech.run(Dataset(frame.to_dict('list'),domain),workload,p['synthetic_n'],
            lambda v:save(folder/'generation_progress.json',dict(v,updated_kst=now())))
        ledger=check_ledger(mech,35 if a.condition=='C0' else 40)
        decoded=decode(pd.DataFrame(synth.to_dict()),schema,inverse)
        audit=integrity(decoded,schema,p['synthetic_n'])
        assert audit['passed'],audit
        verify(p,generation=True)
        decoded.to_csv(folder/'synthetic.csv',index=False)
        np.savez_compressed(folder/'dp_measurements.npz',
            **{f'y{i:04d}':m['noisy'] for i,m in enumerate(mech.measurements_saved)})
        save(folder/'measurement_metadata.json',[{k:v for k,v in m.items() if k!='noisy'} for m in mech.measurements_saved])
        save(folder/'accounting.json',dict(ledger,epsilon_total=1.,delta_total=1e-6,
            adjacency='add/remove',audit=mech.audit,dp_rng_calls=rng.calls))
        save(folder/'round_audit.json',mech.round_audit)
        save(folder/'integrity.json',audit)
        meta.update(status='passed',synthetic_sha256=sha(folder/'synthetic.csv'),output_n=len(decoded))
    except BaseException as e:
        meta.update(status='failed',error=repr(e))
        traceback.print_exc()
        raise
    finally:
        meta.update(finished_kst=now(),elapsed_seconds=time.monotonic()-start)
        save(folder/'run_metadata.json',meta)
    return 0

if __name__=='__main__':
    sys.exit(main())
