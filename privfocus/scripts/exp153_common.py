"""EXP-153: EXP-147 (SL-AIM + COVERAGE_DEFER + late documentation pairs) with the numeric representation of every
32-state numeric column chosen by a DP rule instead of the manual per-column SL list.

Candidates per column (all 32 states, so domain.json and workload.json are unchanged):
  LIN  equal-width bins over the public range
  SL   0/-1 atoms + equal-width signed-log bins           (the existing C0 representation)
  AL   0/-1 atoms + equal-width bins over the public range (only when 0 or -1 lies in the public range)
     (atoms = the column's documented special codes: schema field `special_values`, default [0, -1]; public input)
Rule: per row e_c = |x - decode_c(encode_c(x))| / (public range width). For c in {SL, AL}:
      S_c = sum_rows clip(e_c - e_LIN, -DELTA, +DELTA), DELTA = 1/64.
      Keep LIN unless the best released score is below -TAU*sd (TAU = 2, sd = noise sd); then take the argmin of SL/AL.
DP:   adding/removing one row changes each released scalar by at most DELTA. All k scalars of a dataset are released
      together with Gaussian noise sd = DELTA*sqrt(k/(2*rho_sel)) (zCDP cost rho_sel = PHI*rho_total); the argmin is
      post-processing. The rest of the run is EXP-147 CoverageLateAIM with rho scaled to (1-PHI)*rho_total.
One generation gives two outputs from the same DP transcript, as EXP-147:  AUTO95 (before the late step), AUTOLATE.
Controls reused unchanged: EXP-147 COV95/COVLATE (manual SL list), EXP-124 BASE.
"""
import math
from pathlib import Path
import numpy as np
import exp124_common as E124
import exp147_common as C147
from exp124_common import now, read, save, sha, atomic_text, source, raw

ROOT = E124.ROOT
RESULT = ROOT / 'results/exp153_auto_representation'
PROTOCOL = RESULT / 'protocol.json'
FREEZE = RESULT / 'freeze_record.json'
STATE = RESULT / 'supervisor_status.json'
AUTH = RESULT / 'authorization_private.json'
DOC = ROOT / 'experiments/EXP-153_auto_representation.md'
PROGRESS = ROOT / '김영석/진행현황/EXP153_표현_자동선택.md'
AIM_PY, EVAL_PY = E124.AIM_PY, E124.EVAL_PY
EXP147 = C147.RESULT
REFERENCE = C147.REFERENCE  # EXP-124
DATASETS = C147.DATASETS    # longest generation first
ARMS = ('AUTOLATE', 'AUTO95')
LABELS = dict(BASE='SL-AIM', COV95='SL-AIM-95+CoverageDefer (EXP-147)', COVLATE='SL-AIM+CoverageDefer+LateDoc (EXP-147)',
              AUTO95='AutoRep-AIM-95+CoverageDefer (before late step)', AUTOLATE='AutoRep-AIM+CoverageDefer+LateDoc')
RESERVE = C147.RESERVE
COVERAGE_STRENGTH = C147.COVERAGE_STRENGTH
DEFER = C147.DEFER
K = 32
DELTA = 1. / (2 * K)
PHI = .01                   # fraction of the total zCDP rho spent on the representation choice
TAU = 2.                    # LIN is kept unless a released score beats it by TAU noise sd (post-processing)
SEED_BASE = 1530000         # public sampling RNG of the final draw only; DP noise = SecretRNG (OS entropy)
CORES = list(range(32, 44))
WORKERS = 3
doc_pairs = C147.doc_pairs


def run_dir(ds, arm, rep):
    if arm in ARMS: return RESULT / 'runs' / ds / arm / f'rep{rep}'
    return C147.run_dir(ds, arm, rep)


def eval_dir(ds, arm, rep):
    if arm in ARMS: return RESULT / 'evaluation' / ds / arm / f'rep{rep}'
    return C147.eval_dir(ds, arm, rep)


def restricted_dir(ds, arm, rep):
    if arm in ARMS: return RESULT / 'restricted_diagnostics' / ds / arm / f'rep{rep}'
    return C147.restricted_dir(ds, arm, rep)


def control_reps(ds, arm):
    return list(range(5))  # EXP-147 COV95/COVLATE and EXP-124 BASE: rep0-4


def jobs():
    return [(ds, r) for ds in DATASETS for r in range(5)]


def cores(slot):
    return CORES[4 * slot:4 * slot + 4]


def env(slot=0):
    e = E124.environment(False, slot)
    e['MPLCONFIGDIR'] = str(RESULT / 'runtime_cache' / f'matplotlib{slot}')
    e.pop('EXP124_SLOT', None); e['EXP153_SLOT'] = str(slot)
    return e


def verify(evaluation=False):
    f = read(FREEZE)
    assert sha(PROTOCOL) == f['protocol_sha256'], 'EXP-153 protocol changed after freeze'
    for p, h in f['sha256' if evaluation else 'generation_sha256'].items():
        assert sha(ROOT / p) == h, 'Frozen file changed: ' + p
    return read(PROTOCOL)


# ---------------------------------------------------------------- representation candidates (public functions only)

def slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


def source_rep(entry):
    """Representation of a column in the existing (manual) C0 input."""
    return 'SL' if 'atoms' in entry else 'LIN'


def choosable(ds):
    """Columns whose representation is chosen: numeric columns stored as 32-state bins in the existing input."""
    s, inv = read(source(ds) / 'schema.json'), read(source(ds) / 'inverse.json')
    return [c for c in s['columns'] if s['fields'][c]['type'] != 'cat' and inv[c]['kind'] == 'bin']


def atoms_of(field):
    """Special codes given a dedicated state: documented codes from the public schema (default 0 and -1) inside the range."""
    return [a for a in field.get('special_values', (0, -1)) if field['min'] <= a <= field['max']]


def candidate_names(field):
    return ['LIN', 'SL'] + (['AL'] if atoms_of(field) else [])


def build_candidate(name, field):
    """Public construction of a representation. Returns (encode(values) -> codes, inverse entry)."""
    lo, hi, integer = field['min'], field['max'], field['type'] == 'int'
    def finish(centers, n_atoms):
        c = np.asarray(centers, float)
        if integer: c[n_atoms:] = np.rint(c[n_atoms:]).clip(lo, hi)
        return c.tolist()
    if name == 'LIN':
        edges = np.linspace(lo, hi, K + 1)
        enc = lambda v: np.clip(np.searchsorted(edges, np.asarray(v, float), side='right') - 1, 0, K - 1).astype('int64')
        return enc, dict(kind='bin', edges=edges.tolist(), centers=((edges[:-1] + edges[1:]) / 2).tolist(), integer=integer,
                         rule='equal-width bins (EXP-153 LIN)')
    atoms = atoms_of(field)
    if name == 'SL':
        edges = np.linspace(slog(lo), slog(hi), K - len(atoms) + 1); mids = (edges[:-1] + edges[1:]) / 2
        centers = finish(list(atoms) + (np.sign(mids) * np.expm1(np.abs(mids))).tolist(), len(atoms)); tr = slog
        extra = dict(transform='signed_log', rule='0/-1 atoms + 32-state signed-log (EXP-153 SL = EXP-114 rule)')
    elif name == 'AL':
        assert atoms, 'AL needs an atom in the public range'
        edges = np.linspace(lo, hi, K - len(atoms) + 1)
        centers = finish(list(atoms) + ((edges[:-1] + edges[1:]) / 2).tolist(), len(atoms)); tr = lambda x: np.asarray(x, float)
        extra = dict(rule='0/-1 atoms + equal-width bins (EXP-153 AL)')
    else:
        raise ValueError(name)
    def enc(v):
        v = np.asarray(v, float); codes = np.full(len(v), -1, dtype='int64')
        for i, a in enumerate(atoms): codes[v == a] = i
        rest = codes < 0
        codes[rest] = len(atoms) + np.clip(np.searchsorted(edges, tr(v[rest]), side='right') - 1, 0, len(edges) - 2)
        return codes
    return enc, dict(kind='bin', centers=centers, atoms=atoms, edges=edges.tolist(), integer=integer, **extra)


def decoded_centers(entry, field):
    """Values the decoder writes for each state (integer columns: rounded and clipped, as the existing decoders)."""
    c = np.asarray(entry['centers'], float)
    return np.rint(c).clip(field['min'], field['max']) if field['type'] == 'int' else c


class Representations:
    """All candidates of one dataset. The candidate equal to the existing input's representation reuses the existing
    codes and inverse entry bit for bit (so choosing the manual list reproduces the EXP-147 input exactly)."""

    def __init__(self, ds):
        self.ds = ds
        self.schema, self.inverse = read(source(ds) / 'schema.json'), read(source(ds) / 'inverse.json')
        self.domain = read(source(ds) / 'domain.json')
        self.columns = choosable(ds)
        self.fields = {c: self.schema['fields'][c] for c in self.columns}
        self.manual = {c: source_rep(self.inverse[c]) for c in self.columns}
        self.names = {c: candidate_names(self.fields[c]) for c in self.columns}
        self.released = [(c, n) for c in self.columns for n in self.names[c] if n != 'LIN']  # scalars S_c,n

    def values(self, frame, c):
        f = self.fields[c]
        return np.asarray(frame[c], float).clip(f['min'], f['max'])

    def candidate(self, c, name, frame, existing):
        """codes and inverse entry of candidate `name` for column c. existing = the EXP-124 encoding of frame."""
        if name == self.manual[c]:
            return existing[c].to_numpy('int64'), self.inverse[c]
        enc, entry = build_candidate(name, self.fields[c])
        return enc(self.values(frame, c)), entry

    def check_alignment(self, frame, existing):
        """Row alignment of the original-value table and the existing encoding: the public construction of the manual
        representation must give the stored codes (all manual columns for the EXP-114 datasets; equal-width columns for
        Adult/Default, whose SL codes come from the EXP-060 encoder). Returns the checked columns."""
        old = self.ds in E124.DATASETS[:2]; checked = []
        for c in self.columns:
            if old and self.manual[c] != 'LIN': continue
            enc, _ = build_candidate(self.manual[c], self.fields[c])
            assert np.array_equal(enc(self.values(frame, c)), existing[c].to_numpy('int64')), 'row alignment: ' + c
            checked.append(c)
        assert checked, 'no column available for the alignment check'
        return checked

    def errors(self, frame, existing, c):
        """name -> per-row |x - decoded| / range width."""
        f = self.fields[c]; v = self.values(frame, c); out = {}
        for n in self.names[c]:
            codes, entry = self.candidate(c, n, frame, existing)
            assert codes.min() >= 0 and codes.max() < K
            out[n] = np.abs(v - decoded_centers(entry, f)[codes]) / (f['max'] - f['min'])
        return out

    def statistics(self, frame, existing):
        """(column, candidate) -> S. Private quantity: never saved or printed."""
        S = {}
        for c in self.columns:
            e = self.errors(frame, existing, c)
            for n in self.names[c]:
                if n != 'LIN': S[(c, n)] = float(np.clip(e[n] - e['LIN'], -DELTA, DELTA).sum())
        assert list(S) == self.released
        return S

    def noise_sd(self, rho_sel):
        return DELTA * math.sqrt(len(self.released) / (2 * rho_sel))

    def choose(self, S, rho_sel=None, rng=None):
        """Choice per column. rho_sel=None: no noise (public fixtures / non-DP design check only)."""
        sd = 0. if rho_sel is None else self.noise_sd(rho_sel)
        noisy = dict(S) if rho_sel is None else {k: v + float(rng.normal(0., sd)) for k, v in S.items()}
        choice = {}
        for c in self.columns:
            score = {n: noisy[(c, n)] for n in self.names[c] if n != 'LIN'}
            best = min(score, key=lambda n: (score[n], n))
            choice[c] = best if score[best] < -TAU * sd else 'LIN'  # near ties and exact ties -> LIN
        return choice, sd

    def encode(self, frame, existing, choice):
        """Encoded table and inverse for a choice. Unchosen columns (categorical, small integers) are unchanged."""
        out, inv = existing.copy(), dict(self.inverse)
        for c in self.columns:
            codes, entry = self.candidate(c, choice[c], frame, existing)
            out[c] = codes; inv[c] = entry
        assert list(out.columns) == self.schema['columns']
        assert all(int(out[c].min()) >= 0 and int(out[c].max()) < self.domain[c] for c in out.columns)
        return out, inv


def read_private(ds, path):
    import pandas as pd
    s = read(source(ds) / 'schema.json')
    return pd.read_csv(path, keep_default_na=False, dtype={c: str for c, f in s['fields'].items() if f['type'] == 'cat'})


def public_frame(ds, discrete):
    """Public raw-valued table for fixtures: the existing decoder applied to public random states."""
    s, inv = read(source(ds) / 'schema.json'), read(source(ds) / 'inverse.json')
    if ds in E124.DATASETS[:2]:
        from run_exp022_generator import decode
        return decode(discrete, s, inv)
    from exp114_generate import decode
    return decode(discrete, s, inv, integer_c0=True)
