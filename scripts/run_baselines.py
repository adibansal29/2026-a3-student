"""Reproducible real-data baseline stages; outputs stay outside submission/."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from harness.feature_names import BASE_RANKER_CHANNELS
from scripts.baseline_utils import batched_predict, cache_split, evaluate_scores, file_sha256, fused_predictions
from scripts.lambdamart_utils import default_params, fit


def run_learned_baseline(kind, train, dev, out_dir, config):
    """Fit one fixed baseline, check staff reload, and score TRAIN/DEV in batches."""
    if kind not in ('lambdamart', 'pointwise', 'pairwise'):
        raise ValueError('unknown learned baseline')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / ('model.txt' if kind == 'lambdamart' else f'{kind}_model.pt')
    if artifact.exists():
        raise FileExistsError(f'refusing to replace existing baseline artifact: {artifact}')
    started = time.perf_counter()
    report = {'kind': kind, 'history': [], 'best_epoch': None,
              'started_at_utc': datetime.now(timezone.utc).isoformat()}
    if kind == 'lambdamart':
        import lightgbm as lgb
        params = default_params(config['num_leaves'], config['learning_rate'], config['min_data_in_leaf'],
                                config['lambda_l2'], config['seed'], num_threads=config['threads'])
        model = fit(*train, params, config['trees'])
        model.save_model(str(artifact))
        scorer = lambda X: model.predict(X, num_threads=config['threads'])
        loaded = lgb.Booster(model_file=str(artifact))
        reloaded = lambda X: loaded.predict(X, num_threads=config['threads'])
        report['params'] = params
        report['num_trees'] = model.num_trees()
        batch_size = 4096
    else:
        import torch
        from harness.neural import load_scorer, make_scorer, save_scorer
        from submission.pointwise_pairwise import train_model
        settings = dict(config['neural'])
        torch.set_num_threads(settings.pop('threads'))
        network, standardizer, history = train_model(kind, train, dev, seed=config['seed'], verbose=True, **settings)
        save_scorer(str(artifact), network, standardizer)
        scorer, reloaded = make_scorer(network, standardizer), load_scorer(str(artifact))
        report.update({'history': history, 'best_epoch': max(history, key=lambda row: row['dev_ndcg@10'])['epoch'],
                       'params': {'seed': config['seed'], **config['neural']}})
        batch_size = settings['batch_size']
    report['fit_save_reload_seconds'] = time.perf_counter() - started
    report['reload_matches'] = True
    for name, (X, y, qids) in [('train', train), ('dev', dev)]:
        begin = time.perf_counter()
        scores = batched_predict(scorer, X, batch_size)
        report[f'{name}_prediction_seconds'] = time.perf_counter() - begin
        reload_scores = batched_predict(reloaded, X, batch_size)
        if not np.array_equal(scores, reload_scores):
            raise ValueError(f'{kind} staff reload changed {name} scores')
        report[name] = evaluate_scores(scores, y, qids)
        np.save(out_dir/f'{name}-scores.npy', scores, allow_pickle=False)
    report['artifact'] = {'path': str(artifact.resolve()), 'sha256': file_sha256(artifact),
                          'size_bytes': artifact.stat().st_size}
    report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    report['total_seconds'] = time.perf_counter() - started
    return report


def process_memory():
    """Record process counters; these are not machine-wide or cgroup limits."""
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)] + [
                (name,ctypes.c_size_t) for name in ['peak_working_set','working_set','peak_paged_pool','paged_pool',
                                                  'peak_nonpaged_pool','nonpaged_pool','committed','peak_committed']]
        counts = Counters()
        counts.cb = ctypes.sizeof(counts)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        reader = ctypes.windll.psapi.GetProcessMemoryInfo
        reader.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not reader(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(counts),counts.cb):
            raise OSError('cannot read process memory counters')
        return {'method':'Windows GetProcessMemoryInfo',
                'peak_working_set_mib': counts.peak_working_set / 1048576,
                'peak_committed_mib': counts.peak_committed / 1048576}
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'method':'getrusage ru_maxrss', 'peak_working_set_mib': usage / (1048576 if sys.platform=='darwin' else 1024)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', required=True, choices=['cache','fusion','lambdamart','pointwise','pairwise'])
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    out = Path(config['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    report_path = out/f'{args.stage}-metrics.json'
    if report_path.exists():
        raise FileExistsError(f'existing completed stage: {report_path}')
    begin = time.perf_counter()
    datasets = {}
    for name in ['train','dev']:
        item = config['data'][name]
        datasets[name] = cache_split(item['path'],Path(config['cache_dir'])/name,n_features=item['features'],
                                    expected_rows=item['rows'],expected_sha256=item['sha256'])
        print(f"{name}: {len(datasets[name][0]):,} rows ready", flush=True)
    train, dev = datasets['train'], datasets['dev']
    if set(train[2]).intersection(dev[2]):
        raise ValueError('TRAIN/DEV queries overlap')
    if args.stage == 'cache':
        report = {'rows': {name:len(value[0]) for name,value in datasets.items()}, 'source_checksums_verified':True}
    elif args.stage == 'fusion':
        report = {'methods': {}}
        for method in [*BASE_RANKER_CHANNELS,'rrf','combsum','combmnz']:
            method_begin = time.perf_counter()
            scores_by_split = {}
            for name,(X,y,qids) in datasets.items():
                scores = X[:,BASE_RANKER_CHANNELS[method]-1] if method in BASE_RANKER_CHANNELS else fused_predictions(X,qids,method)
                scores_by_split[name] = evaluate_scores(scores,y,qids)
            scores_by_split['seconds'] = time.perf_counter()-method_begin
            report['methods'][method] = scores_by_split
            print(f"{method}: TRAIN {scores_by_split['train']['aggregate']} DEV {scores_by_split['dev']['aggregate']}",flush=True)
    else:
        report = run_learned_baseline(args.stage,train,dev,out/args.stage,config['models'])
        print(f"{args.stage}: TRAIN {report['train']['aggregate']} DEV {report['dev']['aggregate']}",flush=True)
    report.update({'status':'complete','stage':args.stage,'elapsed_seconds':time.perf_counter()-begin,
                   'memory':process_memory(),'recorded_at_utc':datetime.now(timezone.utc).isoformat()})
    report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if args.stage in ['pointwise','pairwise']:
        (out/args.stage/'history.json').write_text(json.dumps(report['history'],indent=2)+'\n',encoding='utf-8')
    print(f'Completed {args.stage}: {report_path}; memory={report["memory"]}',flush=True)


if __name__ == '__main__':
    main()
