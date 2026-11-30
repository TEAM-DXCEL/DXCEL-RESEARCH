"""Public-grid Gaussian selection and atom-excluded LINEAR numeric states."""
import copy, math
import numpy as np
import pandas as pd
import exp131_132_common as C

def grid(field,intervals=2**20):
    lo,hi=float(field['min']),float(field['max'])
    assert math.isfinite(lo) and math.isfinite(hi) and hi>=lo
    integer=field['type']=='int'
    if integer:
        assert lo==int(lo) and hi==int(hi)
        n=int(hi-lo)
    else:n=intervals if hi>lo else 0
    return dict(lo=lo,hi=hi,intervals=n,size=n+1,integer=integer,
                step=1. if integer else (hi-lo)/n if n else 0.,
                precision_source='registered integer type' if integer else
                'public normalized 20-bit grid; source recording precision unregistered',
                tie='lower index',origin=lo)

def indexes(values,g,strict=False):
    v=np.asarray(values,dtype=float)
    assert np.isfinite(v).all()
    if strict:
        assert np.all(v>=g['lo']) and np.all(v<=g['hi'])
        if g['integer']:assert np.array_equal(v,np.rint(v))
    if g['intervals']==0:return np.zeros(v.shape,dtype=np.int64)
    q=(np.clip(v,g['lo'],g['hi'])-g['lo'])/g['step']
    low=np.floor(q);ids=low+(q-low>0.5)
    return np.clip(ids,0,g['intervals']).astype(np.int64)

def values(ids,g):
    return g['lo']+np.asarray(ids)*g['step']

def eligible(schema,inverse):
    out=[]
    for c in schema['columns']:
        f=schema['fields'][c]
        if f['type']=='cat':continue
        i=inverse[c]
        if i['kind']=='integer':
            assert f['type']=='int' and f['max']-f['min']+1<=32
            continue
        if f['min']==f['max']:continue
        out.append(c)
    return out

def select_column(v,g,sigma,total_candidates,rng,alpha=.01,cap=2,cmin=2,chunk=65536):
    """Enumerate EVERY public candidate including all zero cells. Exact counts stay local."""
    ids=indexes(v,g,strict=True)
    unique,counts=np.unique(ids,return_counts=True)
    threshold=float(cmin+sigma*np.sqrt(2*np.log(total_candidates/alpha)))
    kept=[]
    for start in range(0,g['size'],chunk):
        end=min(start+chunk,g['size']);noisy=np.asarray(rng.normal(0.,sigma,end-start),dtype=float)
        a,b=np.searchsorted(unique,[start,end])
        noisy[unique[a:b]-start]+=counts[a:b]
        loc=np.flatnonzero(noisy>=threshold)
        if len(loc):
            rank=np.lexsort((loc,-noisy[loc]))[:cap]
            kept.extend((float(noisy[j]),int(start+j)) for j in loc[rank])
            kept=sorted(kept,key=lambda x:(-x[0],x[1]))[:cap]
    chosen=[i for _,i in kept]
    return dict(indices=chosen,values=values(chosen,g).astype(float).tolist(),
        noisy_counts=[v for v,_ in kept],sigma=float(sigma),threshold=threshold,
        total_public_candidates=int(total_candidates),grid=g,
        method='full public-support Gaussian histogram computed in chunks',
        exact_counts_saved=False)

def baseline_encode(frame,schema,inverse):
    out={}
    for c in schema['columns']:
        info=inverse[c];v=frame[c]
        if info['kind']=='cat':
            out[c]=v.astype(str).map({str(x):i for i,x in enumerate(info['values'])}).to_numpy(dtype=np.int64)
        elif info['kind']=='integer':
            out[c]=v.to_numpy(dtype=np.int64)-info['min']
        else:
            edges=np.asarray(info['edges'])
            out[c]=np.clip(np.searchsorted(edges,v.to_numpy(float),side='right')-1,0,len(edges)-2)
    return pd.DataFrame(out)[schema['columns']]

def rank_value(r,lo,atoms):
    v=np.asarray(r,dtype=float)+lo
    for a in sorted(atoms):v=v+(v>=a)
    return v

def specification(g,ids):
    assert 0<len(ids)<=2 and len(set(ids))==len(ids)
    ids=list(map(int,ids));atoms=values(ids,g).astype(float).tolist();k=32-len(ids)
    if g['integer']:
        total=g['size']-len(ids);k=min(k,total)
        edges=np.floor(np.linspace(0,total,k+1)).astype(int)
        assert np.all(np.diff(edges)>0)
        centers=atoms+rank_value((edges[:-1]+edges[1:]-1)/2,g['lo'],atoms).tolist()
        info=dict(kind='auto_atom',grid=g,indices=ids,atoms=atoms,rank_edges=edges.tolist(),centers=centers,
                  ordinary_rule='linear ranks of public integers excluding selected values; no added rounding')
    else:
        removed=sorted((max(g['lo'],g['lo']+(j-.5)*g['step']),
                        min(g['hi'],g['lo']+(j+.5)*g['step'])) for j in ids)
        merged=[]
        for a,b in removed:
            if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
            else:merged.append([a,b])
        segments=[];p=g['lo']
        for a,b in merged:
            if a>p:segments.append([p,a])
            p=max(p,b)
        if p<g['hi']:segments.append([p,g['hi']])
        total=sum(b-a for a,b in segments)
        if total<=0:
            k=0;edges=np.array([0.]);reps=[]
        else:
            edges=np.linspace(0,total,k+1);reps=[]
            for rank in (edges[:-1]+edges[1:])/2:
                previous=0.
                for a,b in segments:
                    if rank<previous+b-a or b==segments[-1][1]:
                        v=a+rank-previous
                        for _ in range(20):
                            if int(indexes([v],g)[0]) not in ids:break
                            v=float(np.nextafter(v,b))
                        assert int(indexes([v],g)[0]) not in ids
                        reps.append(float(v));break
                    previous+=b-a
        info=dict(kind='auto_atom',grid=g,indices=ids,atoms=atoms,rank_edges=edges.tolist(),
                  removed=merged,segments=segments,centers=atoms+reps,
                  ordinary_rule='linear remaining public length excluding selected grid cells')
    assert len(info['centers'])<=32 and len(set(info['centers']))==len(info['centers'])
    assert np.array_equal(encode_numeric(info['centers'],info),np.arange(len(info['centers'])))
    return info

def encode_numeric(v,info):
    v=np.asarray(v,dtype=float);g=info['grid'];atoms=info['atoms'];a=len(atoms)
    if g['integer']:
        rank=v-g['lo']-np.searchsorted(sorted(atoms),v,side='left')
        membership=[v==value for value in atoms]
    else:
        rank=v-g['lo']
        for lo,hi in info['removed']:rank-=np.clip(v-lo,0,hi-lo)
        idx=indexes(v,g);membership=[idx==j for j in info['indices']]
    edges=np.asarray(info['rank_edges'])
    codes=a+np.clip(np.searchsorted(edges,rank,side='right')-1,0,max(0,len(edges)-2))
    for i,mask in enumerate(membership):codes=np.where(mask,i,codes)
    assert np.all(codes>=0) and np.all(codes<len(info['centers']))
    return codes.astype(np.int64)

def encode(frame,schema,baseline_inverse,selection):
    inverse=copy.deepcopy(baseline_inverse);out=baseline_encode(frame,schema,baseline_inverse)
    for c,sel in selection.items():
        if not sel['indices']:continue
        info=specification(sel['grid'],sel['indices']);inverse[c]=info
        out[c]=encode_numeric(frame[c].to_numpy(float),info)
    domain={c:len(i['values']) if i['kind']=='cat' else int(i['max']-i['min']+1) if i['kind']=='integer'
            else len(i['centers']) for c,i in inverse.items()}
    return out[schema['columns']],domain,inverse

def decode(discrete,schema,inverse):
    out={}
    for c in schema['columns']:
        info=inverse[c];ids=np.asarray(discrete[c],dtype=int)
        if info['kind']=='cat':out[c]=np.asarray(info['values'],dtype=object)[ids]
        elif info['kind']=='integer':out[c]=ids+info['min']
        else:out[c]=np.asarray(info['centers'])[ids]
    return pd.DataFrame(out)[schema['columns']]
