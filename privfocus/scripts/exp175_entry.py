"""EXP-175 process entry points.

  generate (aim env)     exp168_entry.generate unchanged, with exp175_common.patch(condition): EXP-170 release reused,
                         condition protocol (coverage 0, defer off, LATE list / reserve), then exp175_common.validate
  evaluate (privpgd env) exp149_evaluate.evaluate unchanged
Arguments: generate|evaluate --condition F_RAG|F_NOLATE --dataset DS --rep R [--public --out DIR] [--arm PT_UNIF|PT_MID]
No checkpoint and no retry of a private start (exp168_entry writes private_started.json with mode 'x').
"""
import argparse
import os
import sys
from pathlib import Path
import exp175_common as K


def parse(argv):
    p = argparse.ArgumentParser(); p.add_argument('--condition', choices=K.CONDITIONS, required=True)
    p.add_argument('--dataset', choices=K.DATASETS, required=True); p.add_argument('--rep', type=int, choices=range(5), default=0)
    p.add_argument('--public', action='store_true'); p.add_argument('--out'); p.add_argument('--arm', choices=K.ARMS)
    return p.parse_args(argv)


def generate(argv):
    a = parse(argv)
    if not a.public:
        assert K.AUTH.exists() and K.FREEZE.exists(), 'private generation requires the freeze and the authorization record'
        auth = K.read(K.AUTH); assert auth['approved'] is True and auth['protocol_sha256'] == K.sha(K.PROTOCOL) and auth['freeze_sha256'] == K.sha(K.FREEZE)
    C = K.patch(a.condition)
    import exp168_entry as E
    if a.public:
        assert a.out
        rel = K.E170 / 'tests/public_generation' / a.dataset / 'release'
        args = ['--dataset', a.dataset, '--rep', str(a.rep), '--public', '--out', a.out, '--release', str(rel)]
    else:
        rel = K.release_dir(a.dataset, a.rep); args = ['--dataset', a.dataset, '--rep', str(a.rep)]
    r = K.read(rel / 'release.json')
    assert r['experiment'] == 'EXP-170' and r['code'].startswith('exp170_atoms') and r['status'] == 'passed' and r['public_fixture'] == a.public
    E.generate(args)
    base = Path(a.out) if a.public else K.branch(a.condition) / 'runs'
    rd = K.run_dir(a.condition, a.dataset, 'PT_UNIF', a.rep, base)
    for arm in K.ARMS:
        p = K.run_dir(a.condition, a.dataset, arm, a.rep, base) / 'run_metadata.json'; m = K.read(p)
        m.update(experiment='EXP-175', condition=a.condition, parent_experiment='EXP-170', reused_release=str(rel.relative_to(K.ROOT)),
                 late_enabled=a.condition == 'F_RAG', code_entry='exp175_entry (exp168_entry.generate unchanged via exp175_common.patch)')
        K.save(p, m)
    K.save(rd / 'ablation_check.json', K.validate(rd, a.condition))


def evaluate(argv):
    a = parse(argv); assert not a.public and a.arm
    C = K.patch(a.condition)
    import exp149_evaluate as E
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    K.verify(True, a.condition)
    rd, ed = K.run_dir(a.condition, a.dataset, a.arm, a.rep), K.eval_dir(a.condition, a.dataset, a.arm, a.rep)
    m = K.read(rd / 'run_metadata.json')
    assert m['status'] == 'passed' and m['experiment'] == 'EXP-175' and m['condition'] == a.condition
    assert K.sha(rd / 'synthetic.csv') == m['synthetic_sha256'] and K.read(rd / 'accounting.json')['passed']
    assert m['train_sha256'] == K.sha(C.folder(a.dataset) / 'train.csv')
    assert m['release_sha256'] == K.sha(K.release_dir(a.dataset, a.rep) / 'release.json')
    assert K.read(K.run_dir(a.condition, a.dataset, 'PT_UNIF', a.rep) / 'ablation_check.json')['passed']
    ed.mkdir(parents=True, exist_ok=False)
    E.evaluate(a.dataset, rd / 'synthetic.csv', rd / 'run_metadata.json', ed, f'exp175_{a.condition}_{a.dataset}_{a.arm}_rep{a.rep}', a.rep)


if __name__ == '__main__':
    {'generate': generate, 'evaluate': evaluate}[sys.argv[1]](sys.argv[2:])
