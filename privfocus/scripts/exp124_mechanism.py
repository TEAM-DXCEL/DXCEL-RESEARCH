"""Private forest initialization plus unchanged AIM adaptive selection principle.

Conditioned on prior DP transcripts, each initial unweighted residual score has
add/remove sensitivity1. Its noise penalty uses public domains/budgets only.
The EM costs epsilon^2/8 zCDP; all histogram costs1/(2sigma^2).
"""
import math
import numpy as np
from exp108_generate import JournaledAIM,check_ledger
from aim_multires_exp068 import compile_workload,filter_candidates,query_for
from mbi import LinearMeasurement,estimation,junction_tree


def pair_count(domain,pairs):
    parent={c:c for c in domain}
    def root(x):
        while parent[x]!=x:x=parent[x]
        return x
    rank=0
    for a,b in pairs:
        u,v=root(a),root(b)
        if u!=v:parent[u]=v;rank+=1
    return min(max(1,(len(domain)-1)//2),rank)


def forest_candidates(pairs,selected,domain,size_limit):
    parent={c:c for c in domain}
    def root(x):
        while parent[x]!=x:x=parent[x]
        return x
    for a,b in selected:parent[root(a)]=root(b)
    return [c for c in pairs if root(c[0])!=root(c[1]) and
        junction_tree.hypothetical_model_size(domain,[(v,) for v in domain]+list(selected)+[c])<=size_limit]


def initial_score(answer,estimate,sigma,cells):
    return float(np.linalg.norm(answer-estimate,1)-math.sqrt(2/math.pi)*sigma*cells)


class AutoRelationAIM(JournaledAIM):
    def __init__(self,*args,policy,random_seed,**kw):
        assert policy in ('RANDOM','AUTO')
        super().__init__(*args,**kw);self.policy=policy;self.public_random=np.random.default_rng(random_seed)
        self.phase='initial_1way';self.initial_selection=[]

    def charge(self,kind,rho,**detail):
        super().charge(kind,rho,phase=self.phase,**detail)

    def run(self,data,workload,num_synth_rows,progress=None):
        assert not self.multires and not self.triples and not self.forced
        candidates=compile_workload(workload)
        operators={c:query_for(c,data.domain,self.fields,self.inverse,False) for c in candidates}
        assert all(q is None for q,_ in operators.values())
        def project(m,c):return np.asarray(m.project(c).datavector())
        answers={c:project(data,c) for c in candidates} # internal only, never logged
        one=[c for c in candidates if len(c)==1];pairs=sorted(c for c in candidates if len(c)==2)
        assert len(one)==len(data.domain)
        k=pair_count(data.domain,pairs);assert k>0
        # For this public domain cap, every possible k-edge forest fits before
        # any query. This prevents outcome-dependent initial budget redesign.
        upper=(sum(data.domain.size(c) for c in one)+k*max(data.domain.size(c) for c in pairs))*8/1048576
        assert upper<self.max_model_size*.15
        rho_one=.05*self.rho;rho_pairs=.10*self.rho;rho_select=(.05*self.rho if self.policy=='AUTO' else 0.)
        measurements=[]
        def emit(stage,t=0):
            if progress:progress(dict(stage=stage,round=t,rho_used=sum(v['rho'] for v in self.costs),rho_budget=self.rho))
        def measure(c,sigma):
            cells=operators[c][1];y=answers[c]+self.gaussian_noise(sigma,cells)
            measurements.append(LinearMeasurement(y,c,stddev=sigma))
            self.measurements_saved.append(dict(clique=c,stddev=float(sigma),cells=cells,aggregated=False,noisy=y.copy(),phase=self.phase))
        def fit(warm=None):
            variances=np.asarray([m.stddev**2*np.size(m.noisy_measurement) for m in measurements])
            total=max(1.,float(np.average([np.sum(m.noisy_measurement) for m in measurements],weights=1/variances)))
            return estimation.MirrorDescent().estimate(data.domain,measurements,known_total=total,iters=self.max_iters,warm_start=warm)
        sigma_one=math.sqrt(len(one)/(2*rho_one))
        for c in one:measure(c,sigma_one)
        emit('initial_1way');model=fit()
        sigma_pair=math.sqrt(k/(2*rho_pairs));selected=[]
        self.phase='initial_selection'
        for t in range(k):
            eligible=forest_candidates(pairs,selected,data.domain,self.max_model_size*.15)
            assert eligible,'Public graph feasibility invariant failed'
            if self.policy=='AUTO':
                scores={c:initial_score(answers[c],project(model,c),sigma_pair,operators[c][1]) for c in eligible}
                c=self.exponential_mechanism(scores,math.sqrt(8*rho_select/k),sensitivity=1.)
            else:c=eligible[int(self.public_random.integers(len(eligible)))]
            selected.append(c)
            self.initial_selection.append(dict(step=t+1,clique=list(c),candidates=len(eligible),policy=self.policy,
                selection_rho=rho_select/k if self.policy=='AUTO' else 0.,measurement_sigma=sigma_pair))
            emit('initial_selection')
        self.phase='initial_pairs'
        for c in selected:measure(c,sigma_pair)
        cliques=list(dict.fromkeys(one+selected));potentials=model.potentials.expand(cliques);model=fit(potentials)
        initial_used=sum(x['rho'] for x in self.costs);initial_measurement=sum(.5/m['stddev']**2 for m in self.measurements_saved)
        assert abs(initial_used-rho_one-rho_pairs-rho_select)<1e-12
        remaining_pool=self.rho-initial_used;rounds=self.rounds or 16*len(data.domain)
        sigma=math.sqrt(rounds/(2*.9*remaining_pool));eps=math.sqrt(8*.1*remaining_pool/rounds)
        used=initial_used;t=0;stop=False;self.phase='adaptive';emit('adaptive')
        while not stop:
            t+=1
            if self.rho-used<2*(.5/sigma**2+eps**2/8):
                left=self.rho-used;sigma=math.sqrt(1/(2*.9*left));eps=math.sqrt(8*.1*left);stop=True
            rs,rm=eps**2/8,.5/sigma**2;used+=rs+rm
            small=filter_candidates(candidates,model,self.max_model_size*used/self.rho)
            if not small:raise RuntimeError('No candidate fits public PGM size limit')
            errors={c:w*initial_score(answers[c],project(model,c),sigma,operators[c][1]) for c,w in small.items()}
            c=self.exponential_mechanism(errors,eps,max(abs(w) for w in small.values()))
            measure(c,sigma);z=project(model,c)
            cliques=list(set(m.clique for m in measurements));potentials=model.potentials.expand(cliques);model=fit(potentials)
            change=float(np.linalg.norm(project(model,c)-z,1))
            self.round_audit.append(dict(round=t,clique=c,cells=operators[c][1],sigma=float(sigma),
                selection_rho=float(rs),measurement_rho=float(rm),rho_used=float(used),dp_model_change=change))
            emit('adaptive',t)
            print(f'round={t} clique={c} rho={used/self.rho:.6f}',flush=True)
            if change<=sigma*math.sqrt(2/math.pi)*operators[c][1]:sigma/=2;eps*=2
        model=fit(potentials)
        self.audit=dict(adjacency='add/remove',bounded=self.bounded,rho_budget=float(self.rho),rho_used=float(used),
            initial_cliques=[list(c) for c in one+selected],initial_rho=float(initial_measurement),
            initial_selection_rho=float(rho_select),initial_pair_count=k,initial_policy=self.policy,
            initial_budget_fractions=dict(oneway=.05,selection=.05 if self.policy=='AUTO' else 0.,pairs=.10,adaptive=.80 if self.policy=='AUTO' else .85),
            rounds=t,private_rng='OS entropy, seed/state not saved',histogram_l2_sensitivity=1,
            initial_score_l1_sensitivity=1,max_model_size=self.max_model_size,pair_weights_unchanged=True,
            all_measurements_jointly_fitted=True,score_not_predictive_or_causal_importance=True)
        return model,model.synthetic_data(rows=num_synth_rows)


def build(arm,schema,inverse,rng,hp,forced,random_seed,debit=None):
    kw=dict(fields=schema['fields'],inverse=inverse,prng=rng,multires=False,triples=[],debit=debit,**hp)
    if arm in ('BASE','MANUAL'):return JournaledAIM(1.,1e-6,forced=forced if arm=='MANUAL' else [],**kw)
    return AutoRelationAIM(1.,1e-6,forced=[],policy=arm,random_seed=random_seed,**kw)


def ledger(mech,arm):
    if arm in ('BASE','MANUAL'):return check_ledger(mech,len(mech.audit['initial_cliques']))
    events=mech.costs;rounds=mech.round_audit;k=mech.audit['initial_pair_count'];ni=len(mech.audit['initial_cliques'])
    init_selection=sum(v['selection_rho'] for v in mech.initial_selection)
    measured=sum(.5/m['stddev']**2 for m in mech.measurements_saved)
    selected=init_selection+sum(r['selection_rho'] for r in rounds)
    total=measured+selected;debit=sum(v['rho'] for v in events)
    assert len(mech.measurements_saved)==ni+len(rounds)
    assert sum(v['operation']=='exponential_selection' for v in events)==len(rounds)+(k if arm=='AUTO' else 0)
    assert sum(v['operation']=='gaussian_histogram' for v in events)==len(mech.measurements_saved)
    assert abs(total-debit)<1e-12 and abs(total-mech.audit['rho_used'])<1e-12
    assert abs(total-mech.rho)<1e-10*mech.rho and not mech.bounded
    for phase,f in [('initial_1way',.05),('initial_pairs',.10),('initial_selection',.05 if arm=='AUTO' else 0.)]:
        assert abs(sum(v['rho'] for v in events if v['phase']==phase)-f*mech.rho)<1e-12
    return dict(passed=True,rho_recomputed=float(total),rho_budget=float(mech.rho),initial_queries=ni,
        measurement_queries=len(mech.measurements_saved),selection_queries=sum(v['operation']=='exponential_selection' for v in events),
        initial_selection_rho=init_selection,measurement_rho=measured,selection_rho=selected)
