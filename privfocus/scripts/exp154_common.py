"""EXP-154: uniform re-decoding of existing DP outputs (post-processing only, no new private query, Train never read).

Sources (released synthetic.csv of finished runs, never modified):
  AIM_EW    equal-width 32 bins + reference AIM, midpoint decoding   EXP-104 paper_aligned (Adult/Default), EXP-114 aim (five)   3 runs
  SLAIM     SL representation + SL-AIM (old name C0)                 EXP-124 BASE                                                5 runs
  COVLATE   SL + coverage defer + late documentation pairs           EXP-147 COVLATE                                             5 runs
  AUTOLATE  DP-chosen representation + EXP-147 mechanism             EXP-153 AUTOLATE                                            5 runs

The cell of every numeric 'bin' value is DEFINED as encode(stored value) with the run's public/DP-released representation
(a function of the released CSV, hence post-processing). The value is then redrawn inside that cell with a public seed:
  UNIF_LIN  uniform in the original value space (integers: uniform over the integers of the cell)
  UNIF_REP  uniform in the space where the cell is an equal-width bin: signed-log for SL cells, original space otherwise
            (integers: weight of v = t(v+.5) - t(v-.5)); identical to UNIF_LIN for equal-width cells
AIM_EW has only equal-width cells, so it has one decoder, UNIF. Dedicated 0/-1 cells, categorical and small-integer
columns are unchanged. The stored (midpoint / representative) outputs are the MID condition; their saved evaluations are reused.
"""
import json
from pathlib import Path
import numpy as np
import exp149_common as C149

ROOT = C149.ROOT
RESULT = ROOT / 'results/exp154_uniform_redecoding'
PROTOCOL = RESULT / 'protocol.json'
DATASETS = C149.DATASETS
OLD = ('adult', 'default_credit')
ARMS = dict(
    AIM_EW=dict(reps=3, decoders=('UNIF',), source='EXP-104 paper_aligned / EXP-114 aim', label='AIM equal-width 32 (paper setting)'),
    SLAIM=dict(reps=5, decoders=('UNIF_REP', 'UNIF_LIN'), source='EXP-124 BASE', label='SL-AIM (old name C0)'),
    COVLATE=dict(reps=5, decoders=('UNIF_REP', 'UNIF_LIN'), source='EXP-147 COVLATE', label='SL-AIM + CoverageDefer + LateDoc'),
    AUTOLATE=dict(reps=5, decoders=('UNIF_REP', 'UNIF_LIN'), source='EXP-153 AUTOLATE', label='AutoRep-AIM + CoverageDefer + LateDoc'),
)
PRIMARY = dict(AIM_EW='UNIF', SLAIM='UNIF_REP', COVLATE='UNIF_REP', AUTOLATE='UNIF_REP')
SEED = 154
CORES = list(range(44, 64))
read, save, sha, now = C149.read, C149.save, C149.sha, C149.now
_ROOTS = dict(SLAIM=('results/exp124_slaim_auto_relations', 'BASE'), COVLATE=('results/exp147_c0_coverage_defer_late', 'COVLATE'),
              AUTOLATE=('results/exp153_auto_representation', 'AUTOLATE'))


def raw_folder(ds):
    """Original-valued split folder (schema, and for evaluation Train/Holdout/Test)."""
    return C149.folder(ds)


def source_run(arm, ds, rep):
    if arm == 'AIM_EW':
        if ds in OLD:
            hits = sorted((ROOT / 'results/baseline_pipeline_v1/paper_aligned/aim' / ds).glob(f'n*/eps1.0/seed{rep}'))
            assert len(hits) == 1, hits
            return hits[0]
        return ROOT / 'results/exp114_five_dataset_benchmark/runs' / ds / 'aim' / f'seed{rep}'
    root, a = _ROOTS[arm]
    return ROOT / root / 'runs' / ds / a / f'rep{rep}'


def inverse_path(arm, ds, rep):
    if arm == 'AIM_EW':
        return raw_folder(ds) / 'inverse.json'
    if arm == 'AUTOLATE':
        return source_run(arm, ds, rep) / 'inverse_run.json'
    return (ROOT / 'data/processed/exp060_signedlog_bins' / ds if ds in OLD
            else ROOT / 'data/processed/exp114_five_dataset_benchmark' / (ds + '_c0')) / 'inverse.json'


def transformed_schema(ds):
    """EXP-028 signed-log schema (scale/offset of the EXP-060 'pe_edges' cells); Adult/Default only."""
    return read(ROOT / 'data/processed/exp028_signed_log' / ds / 'schema.json') if ds in OLD else None


def stored_flat(arm, ds, rep):
    """Saved evaluation of the stored (MID) output, in the flat keys of the result table."""
    if arm == 'AIM_EW':
        import exp149_summary as S
        return S.aim_paper(ds)[rep]
    root, a = _ROOTS[arm]
    return read(ROOT / root / 'evaluation' / ds / a / f'rep{rep}' / 'flat_metrics.json')


def run_dir(arm, ds, dec, rep, base=None):
    return (base or RESULT / 'runs') / arm / ds / dec / f'rep{rep}'


def eval_dir(arm, ds, dec, rep, base=None):
    return (base or RESULT / 'evaluation') / arm / ds / dec / f'rep{rep}'


def jobs():
    return [(arm, ds, dec, rep) for ds in DATASETS for arm, a in ARMS.items() for dec in a['decoders'] for rep in range(a['reps'])]


def seed_for(arm, ds, dec, rep):
    """Public decoding seed. The decoder is not part of it: UNIF_REP and UNIF_LIN share the uniform draws, so they are
    identical on equal-width columns and differ only by the within-cell shape on signed-log columns (paired)."""
    assert dec in ARMS[arm]['decoders']
    return [SEED, list(ARMS).index(arm), DATASETS.index(ds), rep]


# ---------------------------------------------------------------- representation of one numeric 'bin' column

def slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


def slog_inv(y):
    y = np.asarray(y, float)
    return np.sign(y) * np.expm1(np.abs(y))


class Cells:
    """Encoder and cell geometry of one 'bin' inverse entry. Three stored formats:
    'edges' only (equal-width), 'atoms'+'edges'(+transform signed_log) (EXP-114 / EXP-153), 'atoms'+'pe_edges' (EXP-060)."""

    def __init__(self, entry, field, tfield=None):
        self.entry, self.field = entry, field
        self.atoms = list(entry.get('atoms', []))
        self.integer = field['type'] == 'int'
        if 'pe_edges' in entry:
            assert tfield is not None and tfield.get('transform') == 'signed_log'
            self.edges = np.asarray(entry['pe_edges'], float); self.scale = tfield['scale']; self.offset = tfield.get('offset', 0)
            self.log = True
        else:
            self.edges = np.asarray(entry['edges'], float); self.scale = None; self.offset = 0
            self.log = entry.get('transform') == 'signed_log'
        self.n = len(self.atoms) + len(self.edges) - 1
        assert self.n == len(entry['centers'])

    def t(self, v):
        """Coordinate in which the ordinary cells are equal-width (continuous)."""
        v = np.asarray(v, float)
        if self.scale is not None:
            return self.scale * slog(v - self.offset)
        return slog(v) if self.log else v

    def t_inv(self, y):
        y = np.asarray(y, float)
        if self.scale is not None:
            return slog_inv(y / self.scale) + self.offset
        return slog_inv(y) if self.log else y

    def encode(self, values):
        v = np.asarray(values, float); code = np.full(len(v), -1, dtype=np.int64)
        for i, a in enumerate(self.atoms): code[v == a] = i
        rest = code < 0
        if self.scale is not None:  # EXP-060: integer signed-log grid (exp028 forward)
            z = np.rint(self.scale * slog(v[rest] - self.offset))
        else:
            z = self.t(v[rest])
        code[rest] = len(self.atoms) + np.clip(np.searchsorted(self.edges, z, side='right') - 1, 0, len(self.edges) - 2)
        return code

    def stored_values(self):
        """Values an existing decoder may have written for each state (raw centers, and rounded/clipped for integers)."""
        c = np.asarray(self.entry['centers'], float)
        return c, np.rint(c).clip(self.field['min'], self.field['max'])

    def integers(self):
        """code -> sorted integers of the public range that encode to it (exact, by enumeration)."""
        if not hasattr(self, '_ints'):
            lo, hi = int(np.ceil(self.field['min'])), int(np.floor(self.field['max']))
            assert hi - lo <= 5_000_000, 'integer range too large to enumerate'
            v = np.arange(lo, hi + 1, dtype=np.int64); k = self.encode(v)
            order = np.argsort(k, kind='stable'); ks = k[order]; cut = np.searchsorted(ks, np.arange(self.n + 1))
            self._ints = [v[order[cut[i]:cut[i + 1]]] for i in range(self.n)]
        return self._ints


def redraw(cells, stored, mode, rng):
    """New values for one column. mode: 'LIN' or 'REP'. Returns (values, audit)."""
    stored = np.asarray(stored, float); code = cells.encode(stored); out = stored.copy()
    raw, rounded = cells.stored_values()
    known = np.isclose(stored, raw[code], rtol=1e-12, atol=0) | (stored == rounded[code])
    audit = dict(rows=len(stored), atom_rows=int((code < len(cells.atoms)).sum()),
                 rows_not_at_their_cell_center=int((~known).sum()), kept_no_integer=0, kept_encode_mismatch=0)
    for k in np.unique(code):
        if k < len(cells.atoms): continue
        rows = np.flatnonzero(code == k); u = rng.random(len(rows))
        if cells.integer:
            ints = cells.integers()[k]
            if len(ints) == 0:  # only possible when the stored value is a non-integer midpoint of an integer-free bin
                out[rows] = np.rint(stored[rows]).clip(cells.field['min'], cells.field['max']); audit['kept_no_integer'] += len(rows); continue
            if mode == 'REP' and cells.log:
                w = cells.t(ints + .5) - cells.t(ints - .5); cdf = np.cumsum(w) / w.sum()
                pick = np.minimum(np.searchsorted(cdf, u, side='right'), len(ints) - 1)
            else:
                pick = np.minimum((u * len(ints)).astype(np.int64), len(ints) - 1)
            out[rows] = ints[pick]
        else:
            lo, hi = cells.edges[k - len(cells.atoms)], cells.edges[k - len(cells.atoms) + 1]
            if mode == 'REP' and cells.log:  # equal-width cells use one formula in both modes (bit-identical)
                x = cells.t_inv(lo + u * (hi - lo))
            else:
                a, b = cells.t_inv(lo), cells.t_inv(hi); x = a + u * (b - a)
            x = np.clip(x, cells.field['min'], cells.field['max'])
            bad = cells.encode(x) != k  # float rounding at a cell edge or an atom: keep the stored value
            x[bad] = stored[rows][bad]; audit['kept_encode_mismatch'] += int(bad.sum())
            out[rows] = x
    assert np.array_equal(cells.encode(out), code) or audit['kept_no_integer'], 'cell changed by re-decoding'
    return out, audit


def redecode(frame, schema, inverse, tschema, decoder, rng):
    """Re-decoded copy of a released synthetic table. decoder: UNIF | UNIF_LIN | UNIF_REP."""
    mode = 'REP' if decoder == 'UNIF_REP' else 'LIN'
    out = frame.copy(); audit = {}
    for c in schema['columns']:
        f = schema['fields'][c]; info = inverse[c]
        if f['type'] == 'cat' or info['kind'] != 'bin': continue
        cells = Cells(info, f, tschema['fields'][c] if tschema and 'pe_edges' in info else None)
        v, audit[c] = redraw(cells, frame[c].to_numpy(float), mode, rng)
        audit[c]['space'] = 'signed_log' if (cells.log and mode == 'REP') else 'original'
        audit[c]['changed_rows'] = int((v != frame[c].to_numpy(float)).sum())
        out[c] = v.astype(np.int64) if f['type'] == 'int' else v
    return out[schema['columns']], audit


def integrity(new, old, schema, inverse):
    assert len(new) == len(old) and list(new.columns) == schema['columns']
    for c, f in schema['fields'].items():
        if f['type'] == 'cat' or inverse[c]['kind'] != 'bin':
            assert new[c].equals(old[c]), c; continue
        v = new[c].to_numpy(float); assert np.isfinite(v).all() and v.min() >= f['min'] and v.max() <= f['max'], c
        if f['type'] == 'int': assert np.array_equal(v, np.rint(v)), c
    return dict(passed=True, rows=len(new), columns=len(schema['columns']))
