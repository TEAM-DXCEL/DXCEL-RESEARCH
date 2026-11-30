"""Isolated EXP-026 paths; EXP-022 data and generator remain read-only."""
from pathlib import Path
from exp022_common import ROOT, DATA, read_json, save_json, sha, now

RESULT = ROOT / 'results/exp026_tabpe_paper_scale'
CONFIG = RESULT / 'protocol.json'
STATE = RESULT / 'supervisor_status.json'
MANIFEST = RESULT / 'source_manifest.json'
PROGRESS = ROOT / '김영석/진행현황/TabPE_재실험_진행현황.md'
PYTHON = ROOT / '.runtime/envs/privpgd/bin/python'
DATASETS = ['adult', 'default_credit', 'bank_marketing', 'census_income_kdd']
LABELS = dict(adult='Adult', default_credit='Default Credit', bank_marketing='Bank Marketing',
              census_income_kdd='Census-Income KDD')


def verify_sources():
    manifest = read_json(MANIFEST)
    changed = [p for p, digest in manifest['sha256'].items() if not Path(p).exists() or sha(p) != digest]
    if changed:
        raise RuntimeError('Frozen inputs/scripts changed: ' + ', '.join(changed))
    return manifest


def run_config(dataset):
    import copy
    cfg = copy.deepcopy(read_json(CONFIG))
    cfg['tabpe']['iterations'] = cfg['iterations_per_dataset'][dataset]
    return cfg
