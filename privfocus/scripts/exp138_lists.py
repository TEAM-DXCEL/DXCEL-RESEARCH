"""EXP-138 frozen manual relation lists (public documentation only) and their public-domain check.

The lists below were fixed on 2026-11-09 from official dataset documentation and public column names only
(experiments/PLAN-20261109_manual_relations_public_docs.md, user decision "권장대로"). No Train/Holdout/Test values,
correlations, synthetic outputs, DP measurements or past AIM selections were used.

  check   (AIM env, public files only): every pair exists in the EXP-124 public workload, canonical column order,
          pair cells, count <= AUTO k, cycles, and the PGM junction-tree size of 1-ways + forced pairs
          -> results/exp138_slaim_manual_public_relations/tests/public_lists.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results/exp138_slaim_manual_public_relations'
PUBLIC = ROOT / 'results/exp124_slaim_auto_relations/public'
MAX_MODEL_SIZE = 80  # MiB, EXP-124 aim.max_model_size

# type: D = definition/formula/recode/N-A condition, M = same quantity in another unit or aggregation,
#       T = time structure. basis: the documentation statement the pair rests on.
RELATIONS = {
    'shoppers': [
        ('Administrative', 'Administrative_Duration', 'M', 'UCI 468: pages visited of a type / total time in that type'),
        ('Informational', 'Informational_Duration', 'M', 'UCI 468: same structure'),
        ('ProductRelated', 'ProductRelated_Duration', 'M', 'UCI 468: same structure'),
        ('SpecialDay', 'Month', 'D', 'UCI 468: SpecialDay = closeness of visit date to a special day (e.g. nonzero Feb 2-12)'),
    ],
    'california_housing': [
        ('AveRooms', 'AveBedrms', 'D', 'sklearn: average rooms / bedrooms per household; bedrooms are rooms'),
        ('Population', 'AveOccup', 'D', 'sklearn: AveOccup = average household members = population / households'),
        ('Latitude', 'Longitude', 'D', 'sklearn: block group latitude / longitude of one location'),
    ],
    'bank_marketing': [
        ('pdays', 'previous', 'D', 'bank-names.txt: pdays -1 = not previously contacted; previous = contacts before this campaign'),
        ('previous', 'poutcome', 'D', 'bank-names.txt: poutcome = outcome of the previous campaign'),
        ('pdays', 'poutcome', 'D', 'bank-names.txt: same previous-campaign block'),
        ('day', 'month', 'T', 'bank-names.txt: last contact day of the month / month of year'),
    ],
    'magic': [
        ('fSize', 'fConc', 'D', 'magic04.names: fConc = ratio of sum of two highest pixels over fSize'),
        ('fSize', 'fConc1', 'D', 'magic04.names: fConc1 = ratio of highest pixel over fSize'),
        ('fConc', 'fConc1', 'D', 'magic04.names: same denominator, highest pixel <= two highest'),
        ('fLength', 'fWidth', 'M', 'magic04.names: major / minor axis of the same ellipse'),
        ('fM3Long', 'fM3Trans', 'M', 'magic04.names: 3rd root of third moment along major / minor axis'),
    ],
    'acs_mobility_ca': [
        ('DIS', 'DEAR', 'D', 'Census ACS disability: DIS recode from six difficulty items incl. hearing'),
        ('DIS', 'DEYE', 'D', 'Census ACS disability: vision item'),
        ('DIS', 'DREM', 'D', 'Census ACS disability: cognitive item'),
        ('NATIVITY', 'CIT', 'D', 'PUMS 2018 dictionary: CIT 1-3 born US/territories/abroad of US parents vs 4-5; NATIVITY native/foreign born'),
        ('MAR', 'RELP', 'D', 'PUMS 2018 dictionary: RELP 01 Husband/wife implies MAR 1 Married'),
        ('ESR', 'COW', 'D', 'PUMS 2018 dictionary: COW 9 unemployed..., COW N/A includes NILF condition'),
        ('ESR', 'JWMNP', 'D', 'PUMS 2018 dictionary: JWMNP N/A = not a worker or worked at home'),
        ('AGEP', 'GCL', 'D', 'PUMS 2018 dictionary: GCL N/A = less than 30 years / institutional GQ'),
    ],
    'adult': [
        ('relationship', 'marital-status', 'D', 'adult.names: Husband/Wife imply a married spouse'),
        ('relationship', 'sex', 'D', 'adult.names: Husband/Wife imply sex'),
    ],
}
HELD = {'shoppers': [('BounceRates', 'ExitRates')], 'acs_mobility_ca': [('ESR', 'WKHP')],
        'adult': [('workclass', 'occupation')]}
EXCLUDED_TARGET = {'shoppers': [('PageValues', 'Revenue')], 'adult': [('capital-gain', 'income'), ('capital-loss', 'income')]}


def read(p):
    return json.loads(Path(p).read_text())


def canonical(ds):
    """Forced pairs as the exact tuples of the public EXP-124 workload (column order matters for AIM candidates)."""
    work = [tuple(v['columns']) for v in read(PUBLIC / ds / 'workload.json')['pairs']]
    out = []
    for a, b, *_ in RELATIONS[ds]:
        hit = [c for c in work if set(c) == {a, b}]
        assert len(hit) == 1, (ds, a, b, hit)
        out.append(hit[0])
    return out, work


def cycles(pairs):
    parent = {}
    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x: x = parent[x]
        return x
    n = 0
    for a, b in pairs:
        u, v = root(a), root(b)
        if u == v: n += 1
        else: parent[u] = v
    return n


def check():
    from mbi import Domain, junction_tree
    from exp124_mechanism import pair_count
    rows = {}
    for ds in RELATIONS:
        domain = Domain.fromdict(read(PUBLIC / ds / 'domain.json'))
        forced, work = canonical(ds)
        k = pair_count(domain, work)
        oneway = [(v,) for v in domain]
        size = junction_tree.hypothetical_model_size(domain, oneway + forced)
        base = junction_tree.hypothetical_model_size(domain, oneway)
        rows[ds] = dict(pairs=[list(c) for c in forced], n=len(forced), auto_k=k, within_k=len(forced) <= k,
                        pair_cells={'x'.join(c): int(domain.size(c)) for c in forced}, cycles=cycles(forced),
                        model_size_mib_oneway=float(base), model_size_mib_with_forced=float(size),
                        max_model_size_mib=MAX_MODEL_SIZE, passed=len(forced) <= k and size <= MAX_MODEL_SIZE,
                        held=[list(c) for c in HELD.get(ds, [])], excluded_target=[list(c) for c in EXCLUDED_TARGET.get(ds, [])])
    cfg = read(ROOT / 'results/exp124_slaim_auto_relations/protocol.json')
    dd = Domain.fromdict(read(PUBLIC / 'default_credit' / 'domain.json'))
    dm = [tuple(p) for p in cfg['manual_pairs']]
    rows['default_credit (EXP-124 MANUAL reused)'] = dict(
        n=len(dm), auto_k=pair_count(dd, [tuple(v['columns']) for v in read(PUBLIC / 'default_credit' / 'workload.json')['pairs']]),
        cycles=cycles(dm), model_size_mib_with_forced=float(junction_tree.hypothetical_model_size(dd, [(v,) for v in dd] + dm)))
    RESULT.joinpath('tests').mkdir(parents=True, exist_ok=True)
    out = dict(passed=all(r['passed'] for k, r in rows.items() if 'passed' in r), datasets=rows,
               inputs='EXP-124 public schema/domain/workload only', private_queries=0, data_values_read=False)
    (RESULT / 'tests/public_lists.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    assert out['passed']


if __name__ == '__main__':
    {'check': check}[sys.argv[1]]()
