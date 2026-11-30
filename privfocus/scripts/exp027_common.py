"""Frozen protocol and paths for AIM warm-start plus native Tab-PE."""
import copy
from pathlib import Path
from exp022_common import ROOT, DATA, read_json, save_json, sha, now

RESULT = ROOT / 'results/exp027_aim_tabpe_warmstart'
CONFIG = RESULT / 'protocol.json'
STATE = RESULT / 'supervisor_status.json'
MANIFEST = RESULT / 'source_manifest.json'
PYTHON = ROOT / '.runtime/envs/privpgd/bin/python'
AIM_PYTHON = ROOT / '.runtime/envs/aim/bin/python'
PROGRESS = ROOT / '김영석/진행현황/AIM_TabPE_WarmStart_진행현황.md'
DOC = ROOT / 'experiments/EXP-027_aim_tabpe_warmstart.md'
DATASETS = ['adult', 'default_credit']
LABELS = {'adult': 'Adult', 'default_credit': 'Default Credit'}
METHODS = {'aim_only': 'AIM 단독 (기존 출력)', 'vanilla': 'Vanilla Tab-PE',
           'hybrid10': 'AIM 10% + Tab-PE', 'hybrid20': 'AIM 20% + Tab-PE',
           'hybrid30': 'AIM 30% + Tab-PE'}
RATIOS = {'aim_only': 1., 'vanilla': 0., 'hybrid10': .1, 'hybrid20': .2, 'hybrid30': .3}


def budgets(method, cfg):
    epsilon, delta = float(cfg['total_epsilon']), float(cfg['delta'])
    if method == 'aim_only':
        return dict(epsilon_init=epsilon, delta_init=delta, epsilon_count=0., delta_count=0.,
                    epsilon_evolution=0., delta_evolution=0.)
    ratio = RATIOS[method]
    result = dict(epsilon_init=ratio * epsilon, delta_init=ratio * delta,
                  epsilon_count=.02 * epsilon, delta_count=.1 * delta,
                  epsilon_evolution=(.98 - ratio) * epsilon,
                  delta_evolution=(.9 - ratio) * delta)
    assert abs(sum(result[k] for k in result if k.startswith('epsilon_')) - epsilon) < 1e-12
    assert abs(sum(result[k] for k in result if k.startswith('delta_')) - delta) < 1e-15
    return result


def verify_sources():
    manifest = read_json(MANIFEST)
    changed = [p for p, h in manifest['sha256'].items() if not Path(p).exists() or sha(p) != h]
    if changed:
        raise RuntimeError('Frozen inputs changed: ' + ', '.join(changed))
    return manifest


def config(dataset, public_root=None):
    cfg = copy.deepcopy(read_json(CONFIG))
    cfg['tabpe']['iterations'] = cfg['iterations_per_dataset'][dataset]
    folder = DATA / dataset
    if public_root is not None:
        public_root = Path(public_root).resolve()
        assert public_root.is_relative_to(RESULT / 'preflight/public_inputs')
        folder = public_root / dataset
        assert read_json(folder / 'provenance.json')['private_data_used'] is False
        cfg['synthetic_n'][dataset] = 64
        cfg['tabpe']['iterations'] = 3
        cfg['checkpoints'][dataset] = [0, 1, 3]
        cfg['wd']['sample_n'] = 32
        cfg['wd']['views_per_order'] = 2
    return cfg, folder
