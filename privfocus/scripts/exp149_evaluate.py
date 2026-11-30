"""EXP-149 evaluation (privpgd env, CPU): the table's evaluators unchanged, as EXP-139 used them.
Adult/Default: eval_v3 v3.4 (flat via eval_v3_runner.flat). Five others: exp114_evaluate.metrics with the EXP-114 protocol
(flat via exp139_evaluate.flat114, which keeps MIA TPR = tpr1_rand). Non-DP; Holdout/Test are read here only.
Usage: exp149_evaluate.py --dataset adult --arm PT_UNIF --rep 0 [--check-dir DIR (re-evaluate an existing output)]
"""
import argparse
import os
import sys
import time
from pathlib import Path
import exp149_common as C


def evaluate(ds, synthetic, meta_path, out, ident, seed):
    import pandas as pd
    src = C.folder(ds); schema = C.read(src / 'schema.json')
    work = out / 'work'; work.mkdir(parents=True, exist_ok=False); t = time.monotonic()
    frame = lambda p: pd.read_csv(p, dtype={c: str for c, f in schema['fields'].items() if f['type'] == 'cat'}, keep_default_na=False)[schema['columns']]
    if ds in ('adult', 'default_credit'):
        import eval_v3
        import eval_v3_runner as V
        manifest = work / 'manifest.json'
        C.save(manifest, dict(outputs=[dict(id=ident, label=ident, dataset=ds, seed=seed, path=str(synthetic), value_format='decoded',
                                            generation_metadata=str(meta_path))]))
        sys.argv = ['eval_v3.py', '--manifest', str(manifest), '--out', str(work / 'v3'), '--workers', '1', '--device', 'cpu', '--no-reference']
        eval_v3.main()
        res = C.read(work / 'v3' / 'runs' / ident / 'result.json')
        assert all(x['status'] == 'passed' for x in res['steps'].values()), res['steps']
        flat = V.flat(res); C.save(out / 'metric_source.json', dict(path=str(work / 'v3' / 'runs' / ident / 'result.json'), engine='unchanged eval_v3'))
    else:
        from exp114_evaluate import metrics
        from exp139_evaluate import flat114
        from sklearn import config_context
        ec = C.read(C.ROOT / 'results/exp114_five_dataset_benchmark/protocol.json')
        tr, ho, te = [frame(src / f'{r}.csv') for r in ('train', 'holdout', 'test')]
        with config_context(working_memory=128):
            res = metrics(ds, frame(synthetic), schema, tr, ho, te, ec, work)
        flat = flat114(res); C.save(out / 'metrics.json', res)
        C.save(out / 'metric_source.json', dict(path=str(out / 'metrics.json'), engine='unchanged EXP114.metrics'))
    C.save(out / 'flat_metrics.json', flat)
    C.save(out / 'completion.json', dict(passed=True, finished_kst=C.now(), elapsed_seconds=time.monotonic() - t, synthetic_sha256=C.sha(synthetic)))
    return flat


def run(ds, arm, rep):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    C.verify(evaluation=True); src = C.run_dir(ds, arm, rep); meta = C.read(src / 'run_metadata.json')
    assert meta['status'] == 'passed' and meta['synthetic_sha256'] == C.sha(src / 'synthetic.csv') and C.read(src / 'accounting.json')['passed']
    assert meta['train_sha256'] == C.sha(C.folder(ds) / 'train.csv')
    out = C.eval_dir(ds, arm, rep); out.mkdir(parents=True, exist_ok=False)
    evaluate(ds, src / 'synthetic.csv', src / 'run_metadata.json', out, f'exp149_{ds}_{arm}_rep{rep}', rep)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--dataset', choices=C.DATASETS, required=True); p.add_argument('--arm', choices=C.ARMS, required=True)
    p.add_argument('--rep', type=int, choices=range(5), required=True); a = p.parse_args(); run(a.dataset, a.arm, a.rep)
