"""EXP-165 process entry points: the EXP-164 steps with ResolutionAIM (pair resolution chosen by the AIM selection).
  release / generate / evaluate — same arguments as the EXP-164 entry. Outputs are restamped experiment='EXP-165'.
"""
import argparse
import os
import sys
from pathlib import Path
import exp165_common as K


def _args(argv):
    p = argparse.ArgumentParser(); p.add_argument('--dataset'); p.add_argument('--rep', type=int, default=0); p.add_argument('--public', action='store_true')
    p.add_argument('--out'); p.add_argument('--release'); p.add_argument('--arm')
    return p.parse_args(argv)


def release(argv):
    C = K.patch()
    import exp164_entry as E
    E.release(argv); a = _args(argv)
    K.relabel((Path(a.out) if a.public else C.release_dir(a.dataset, a.rep)) / 'release.json')


def generate(argv):
    C = K.patch(); K.patch_mechanism()
    import exp164_entry as E
    E.generate(argv); a = _args(argv)
    base = Path(a.out) if a.public else C.RESULT / 'runs'
    for arm in C.ARMS: K.relabel(C.run_dir(a.dataset, arm, a.rep, base) / 'run_metadata.json')


def evaluate(argv):
    C = K.patch()
    import exp149_evaluate as E
    a = _args(argv); assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and a.arm in C.ARMS
    C.verify(evaluation=True); src = C.run_dir(a.dataset, a.arm, a.rep); meta = C.read(src / 'run_metadata.json')
    assert meta['status'] == 'passed' and meta['experiment'] == 'EXP-165' and meta['synthetic_sha256'] == C.sha(src / 'synthetic.csv')
    assert C.read(src / 'accounting.json')['passed'] and meta['train_sha256'] == C.sha(C.folder(a.dataset) / 'train.csv')
    out = C.eval_dir(a.dataset, a.arm, a.rep); out.mkdir(parents=True, exist_ok=False)
    E.evaluate(a.dataset, src / 'synthetic.csv', src / 'run_metadata.json', out, f'exp165_{a.dataset}_{a.arm}_rep{a.rep}', a.rep)


if __name__ == '__main__':
    {'release': release, 'generate': generate, 'evaluate': evaluate}[sys.argv[1]](sys.argv[2:])
