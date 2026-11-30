"""Use official TabDiff model, preprocessing, trainer and inverse; no Test leakage."""
import argparse
import copy
import os
import pickle
import random
import sys
import time
from types import SimpleNamespace
from contextlib import contextmanager
from exp067_common import *

@contextmanager
def forbid_evaluation_inputs():
    enabled=[True]
    def audit(event,args):
        if not enabled[0] or event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(ROOT/'data/raw') or (path.is_relative_to(DATA) and path.name in ['test.csv','holdout.csv']):
            raise RuntimeError('Evaluation/raw file accessed during generator operation: '+str(path))
    sys.addaudithook(audit)
    try:yield
    finally:enabled[0]=False

def official_components():
    sys.path.insert(0,str(REPO))
    import torch
    import src
    from tabdiff.modules.main_modules import Model, UniModMLP
    from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
    from tabdiff.trainer import Trainer
    from utils_train import TabDiffDataset
    return torch,src,Model,UniModMLP,UnifiedCtimeDiffusion,Trainer,TabDiffDataset

def seed_all(seed,torch):
    import numpy as np
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

class LocalLogger:
    """Record train-only progress; no external logging or performance selection."""
    def __init__(self,out,epochs):self.out=out;self.epochs=epochs;self.started=time.monotonic()
    def define_metric(self,*args,**kwargs):pass
    def log(self,value):
        if 'epoch' in value:
            record={k:float(v) if hasattr(v,'item') else v for k,v in value.items()}
            with (self.out/'training_history.jsonl').open('a') as handle:
                import json
                handle.write(json.dumps(record)+'\n')
            save_json(self.out/'training_progress.json',dict(epoch=int(value['epoch']),epochs=self.epochs,
                elapsed_seconds=time.monotonic()-self.started,updated_utc=now(),loss=record['loss/total_loss']))

def build(folder,cfg,device):
    torch,src,Model,Backbone,Diffusion,Trainer,Dataset=official_components()
    info=read_json(folder/'info.json')
    dataset=Dataset(info['name'],str(folder),info,isTrain=True,y_only=False,**cfg['data'])
    cfg=copy.deepcopy(cfg)
    cfg['unimodmlp_params'].update(d_numerical=dataset.d_numerical,categories=(dataset.categories+1).tolist())
    cfg['diffusion_params']['scheduler']='power_mean_per_column'
    cfg['diffusion_params']['cat_scheduler']='log_linear_per_column'
    model=Model(Backbone(**cfg['unimodmlp_params']),**cfg['diffusion_params']['edm_params'])
    diffusion=Diffusion(num_classes=dataset.categories,num_numerical_features=dataset.d_numerical,
        denoise_fn=model,y_only_model=None,**cfg['diffusion_params'],device=device)
    diffusion.to(device)
    return torch,Trainer,dataset,info,diffusion,cfg

def integrity(frame,schema,n):
    import numpy as np
    assert frame.shape==(n,len(schema['columns']))
    assert frame.columns.tolist()==schema['columns'] and not frame.isna().any().any()
    audit={}
    for c,f in schema['fields'].items():
        if f['type']=='cat':
            assert set(frame[c].astype(str)).issubset(set(f['categories'])),(c,frame[c].unique())
        else:
            values=frame[c].to_numpy(float);assert np.isfinite(values).all()
            assert values.min()>=f['min']-1e-4 and values.max()<=f['max']+1e-4,(c,values.min(),values.max())
            audit[c]=dict(min=float(values.min()),max=float(values.max()),fractional_rate=float(np.mean(values!=np.rint(values))))
    assert frame[schema['target']].astype(str).nunique()==2
    return dict(status='passed',rows=n,columns=len(frame.columns),numeric=audit,extra_rounding_or_clipping=False)

def smoke():
    import numpy as np
    start=time.monotonic();cfg=read_json(CONFIG)['tabdiff'];checks=[]
    for d in LABELS:
        folder=RESULT/'preflight/public_inputs'/d;out=RESULT/'preflight'/d;out.mkdir(parents=True,exist_ok=True)
        with forbid_evaluation_inputs():
            torch,*_=official_components();seed_all(67000,torch)
            torch,Trainer,dataset,info,model,effective=build(folder,cfg,torch.device('cpu'))
            torch.set_num_threads(4)
            loader=torch.utils.data.DataLoader(dataset,batch_size=16,shuffle=True,num_workers=0)
            params=copy.deepcopy(effective['train']['main']);params.update(steps=2,batch_size=16,check_val_every=3)
            trainer=Trainer(model,loader,dataset,None,SimpleNamespace(info=info,real_data_size=len(dataset)),
                LocalLogger(out,2),**params,sample_batch_size=16,model_save_path=str(out),result_save_path=str(out),device=torch.device('cpu'))
            trainer.run_loop()
            assert trainer.curr_epoch==2
            for p in model.parameters():assert torch.isfinite(p).all()
            ckpt=out/'model_2.pt'
            torch.save(dict(denoise_fn=model._denoise_fn.state_dict(),num_schedule=model.num_schedule.state_dict(),cat_schedule=model.cat_schedule.state_dict()),ckpt)
            state=torch.load(ckpt,map_location='cpu');model._denoise_fn.load_state_dict(state['denoise_fn'])
            model.num_schedule.load_state_dict(state['num_schedule']);model.cat_schedule.load_state_dict(state['cat_schedule'])
            seed_all(67001,torch);frame=trainer.sample_synthetic(16,ema=False,keep_nan_samples=True)
            frame.to_csv(out/'synthetic.csv',index=False)
            # A small fixture need not contain both targets. Check inverse/category support separately.
            schema=read_json(folder/'schema.json');assert frame.shape==(16,len(schema['columns'])) and not frame.isna().any().any()
            for c,f in schema['fields'].items():
                if f['type']=='cat':assert set(frame[c].astype(str)).issubset(set(f['categories']))
                else:assert np.isfinite(frame[c].to_numpy(float)).all()
            try:
                with (DATA/d/'test.csv').open():pass
            except RuntimeError:guard_passed=True
            else:raise AssertionError('Test access guard failed')
            checks.append(dict(dataset=d,status='passed',public_data_only=True,train_epochs=2,
                generated_rows=16,learnable_schedule=True,checkpoint_roundtrip=True,test_guard_passed=guard_passed))
    verify_sources()
    save_json(RESULT/'preflight_status.json',dict(status='passed',finished_utc=now(),elapsed_seconds=time.monotonic()-start,checks=checks))

def train(dataset,seed,gpu):
    assert gpu is not None and os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    verify_sources();out=run_dir(dataset,seed);out.mkdir(exist_ok=True,parents=True)
    assert not (out/'training_status.json').exists(),'Training already attempted; no silent restart'
    started=time.monotonic()
    with forbid_evaluation_inputs():
        torch,*_=official_components()
        assert gpu_is_idle(gpu),'GPU became occupied before model allocation; no training started'
        assert torch.cuda.is_available(),'CUDA not available in TabDiff environment'
        seed_all(seed,torch)
        device=torch.device('cuda:0');cfg=read_json(CONFIG)['tabdiff']
        torch,Trainer,data,info,model,effective=build(data_dir(dataset),cfg,device)
        torch.set_num_threads(4)
        save_json(out/'training_status.json',dict(status='running',started_utc=now(),physical_gpu=gpu,
            seed=seed,train_rows=len(data),test_read=False,holdout_read=False,formal_dp=False))
        loader=torch.utils.data.DataLoader(data,batch_size=effective['train']['main']['batch_size'],shuffle=True,num_workers=0)
        ckpt=out/'checkpoints';ckpt.mkdir(exist_ok=False)
        with (ckpt/'config.pkl').open('wb') as handle:pickle.dump(effective,handle)
        save_json(out/'effective_model_config.json',effective)
        trainer=Trainer(model,loader,data,None,SimpleNamespace(info=info,real_data_size=len(data)),
            LocalLogger(out,effective['train']['main']['steps']),**effective['train']['main'],
            sample_batch_size=effective['sample']['batch_size'],model_save_path=str(ckpt),result_save_path=str(out/'official_diagnostics'),device=device)
        trainer.run_loop()
        assert trainer.curr_epoch==effective['train']['main']['steps'],'Training did not reach frozen epoch count'
        paths=list(ckpt.glob('best_ema_model_*.pt'));assert len(paths)==1
        save_json(out/'training_status.json',dict(status='passed',finished_utc=now(),elapsed_seconds=time.monotonic()-started,
            physical_gpu=gpu,seed=seed,train_rows=len(data),completed_epochs=trainer.curr_epoch,
            selected_checkpoint=str(paths[0]),checkpoint_sha256=sha(paths[0]),test_read=False,holdout_read=False,
            selection='Official minimum EMA Train loss after epoch4000',formal_dp=False))
    verify_sources()

def sample(dataset,seed,gpu):
    verify_sources();out=run_dir(dataset,seed);meta=read_json(out/'training_status.json');assert meta['status']=='passed'
    assert gpu is not None and os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    assert not (out/'synthetic.csv').exists()
    started=time.monotonic()
    with forbid_evaluation_inputs():
        torch,*_=official_components();assert gpu_is_idle(gpu),'GPU occupied before sampling allocation'
        seed_all(seed+670000,torch);device=torch.device('cuda:0')
        with (out/'checkpoints/config.pkl').open('rb') as handle:cfg=pickle.load(handle)
        torch,Trainer,data,info,model,effective=build(data_dir(dataset),cfg,device)
        trainer=Trainer(model,None,data,None,SimpleNamespace(info=info,real_data_size=len(data)),LocalLogger(out,8000),
            **effective['train']['main'],sample_batch_size=effective['sample']['batch_size'],
            model_save_path=None,result_save_path=None,device=device,ckpt_path=meta['selected_checkpoint'])
        n=read_json(CONFIG)['synthetic_n'][dataset]
        frame=trainer.sample_synthetic(n,keep_nan_samples=True,ema=False)
        audit=integrity(frame,read_json(DATA/dataset/'schema.json'),n)
        frame.to_csv(out/'synthetic.csv',index=False);save_json(out/'integrity.json',audit)
        save_json(out/'run_metadata.json',dict(status='passed',dataset=dataset,method='TabDiff_nonDP',seed=seed,
            sample_seed=seed+670000,synthetic_sha256=sha(out/'synthetic.csv'),synthetic_n=n,
            checkpoint_sha256=meta['checkpoint_sha256'],elapsed_seconds=time.monotonic()-started,
            formal_dp=False,epsilon=None,delta=None,test_read=False,holdout_read=False,finished_utc=now()))
    verify_sources()

def evaluate(dataset,seed):
    import evaluate_exp027_job as evaluation
    import evaluate_exp043_representative_rf as rf
    verify_sources();out=run_dir(dataset,seed);cfg=read_json(CONFIG);start=time.monotonic()
    assert read_json(out/'run_metadata.json')['status']=='passed'
    save_json(out/'evaluation_pipeline_status.json',dict(status='running',started_utc=now()))
    evaluation.CONFIG,evaluation.RESULT=CONFIG,RESULT
    v=evaluation.evaluate_folder(dataset,out,DATA/dataset,cfg,None)
    rf.OUT=RESULT/'rf'
    r=rf.evaluate(dict(dataset=dataset,representative='TabDiff · 비-DP',method='TabDiff_nonDP',seed=seed,
        kind='TSTR',path=str(out/'synthetic.csv'),result_key=f'{dataset}/seed{seed}/TabDiff'))
    assert v['synthetic_sha256']==r['train_sha256']==read_json(out/'run_metadata.json')['synthetic_sha256']
    v.update(dataset=dataset,seed=seed,method='TabDiff_nonDP',formal_dp=False,epsilon=None,delta=None,rf_pr_auc=r['pr_auc'],rf_roc_auc=r['roc_auc'])
    save_json(out/'final_evaluation_summary.json',v);verify_sources()
    save_json(out/'evaluation_pipeline_status.json',dict(status='passed',finished_utc=now(),elapsed_seconds=time.monotonic()-start,
        original_evaluation_code_reused=True,metrics_computed_on_new_synthetic=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','train','sample','evaluate']);p.add_argument('--dataset',choices=list(LABELS));p.add_argument('--seed',type=int);p.add_argument('--gpu',type=int);a=p.parse_args()
    if a.stage=='smoke':smoke()
    elif a.stage=='evaluate':evaluate(a.dataset,a.seed)
    else:globals()[a.stage](a.dataset,a.seed,a.gpu)
