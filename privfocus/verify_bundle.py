"""Read-only audit of the published EXP175 bundle. Python standard library only."""
from pathlib import Path
import ast,hashlib,json,re,sys
P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=read(P/'publication_manifest.json');bad=[]
for rel,v in m['files'].items():
 p=P/rel
 if not p.is_file() or sha(p)!=v['sha256']:bad.append(rel)
 if p.suffix=='.py':ast.parse(p.read_text(),filename=rel)
f=read(P/'results/exp175_full_nocov_late/freeze_record.json')
frozen=[r for r in f['sha256'] if r.startswith(('scripts/','third_party/'))]
assert not bad,('publication file mismatch',bad)
assert all((P/r).is_file() and sha(P/r)==f['sha256'][r] for r in frozen),'frozen source mismatch'
base=P/'results/exp175_full_nocov_late';counts={'generation':0,'evaluation':0}
for c in ['F_RAG','F_NOLATE']:
 cfg=read(base/c/'protocol.json')
 assert sum(map(len,cfg['documentation_pairs'].values()))==(47 if c=='F_RAG' else 0)
 assert cfg['coverage_strength']==0 and cfg['defer_coverage_annealing'] is False
 for ds in cfg['datasets']:
  for rep in range(5):
   for arm in ['PT_UNIF','PT_MID']:
    rd=base/c/'runs'/ds/arm/f'rep{rep}';a=read(rd/'accounting.json');meta=read(rd/'run_metadata.json')
    assert a['passed'] and a['epsilon_upper_bound']<=1+1e-9 and meta['status']=='passed'
    assert meta['private_rng_seed_or_state_saved'] is False
    assert read(base/c/'evaluation'/ds/arm/f'rep{rep}'/'completion.json')['passed']
    counts['evaluation']+=1
    if arm=='PT_UNIF':
     assert read(rd/'ablation_check.json')['passed'];counts['generation']+=1
assert counts=={'generation':70,'evaluation':140}
report={'passed':True,'publication_files':len(m['files']),'frozen_source_files':len(frozen),'runs':counts,'scope':'hashes / source parsing / persisted accounting / completion only; no private reads or new training'}
print(json.dumps(report,ensure_ascii=False,indent=2))
