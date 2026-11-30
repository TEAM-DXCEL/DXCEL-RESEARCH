"""Public-fixture smoke test of the unchanged EXP175 generator; never reads private rows.
Historical absolute data-directory bindings and CPU affinity are redirected only in this demo process.
This is not a private-data launcher and does not disable private authorization / accounting checks.
"""
from pathlib import Path
import argparse,os,sys
ROOT=Path(__file__).resolve().parent
for path in [ROOT/'third_party/aim-reference-exp022/src',ROOT/'third_party/aim-reference-exp022/mechanisms',ROOT/'scripts']:
    sys.path.insert(0,str(path))
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
os.environ['JAX_ENABLE_COMPILATION_CACHE']='false'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
p=argparse.ArgumentParser();p.add_argument('--dataset',default='adult',choices=['adult','default_credit','bank_marketing','shoppers','magic','acs_mobility_ca','california_housing']);p.add_argument('--condition',default='F_RAG',choices=['F_RAG','F_NOLATE']);p.add_argument('--out',required=True);a=p.parse_args()
import exp149_common as C
# Raw CSV files are intentionally absent from the distribution. The frozen entry point constructs a public fixture.
def public_folder(ds):
    prefix='exp022_dp_benchmark' if ds in ('adult','default_credit') else 'exp114_five_dataset_benchmark'
    return ROOT/'data/processed'/prefix/ds
C.folder=public_folder
C.cores=lambda slot:list(sorted(os.sched_getaffinity(0)))[:4]
import exp175_entry as E
E.generate(['--condition',a.condition,'--dataset',a.dataset,'--rep','0','--public','--out',str(Path(a.out).resolve())])
