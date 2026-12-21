"""Fixed-duration, query-grouped LambdaMART trials with no outer-fold stopping."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.baseline_utils import batched_predict, cache_split, evaluate_scores, file_sha256, query_blocks
from scripts.experiment_runner import summarize_folds
from scripts.lambdamart_utils import default_params, group_sizes
from scripts.run_baselines import process_memory


def fold_rows(qids, folds):
    """Validate an exact query partition and return source-ordered row indices."""
    blocks = list(query_blocks(qids))
    names = {name for name, _, _ in blocks}
    if len(folds) < 2 or any(not fold for fold in folds):
        raise ValueError('at least two nonempty query folds are required')
    assigned = [str(q) for fold in folds for q in fold]
    if len(set(assigned)) != len(assigned) or set(assigned) != names:
        raise ValueError('folds must partition every TRAIN query exactly once')
    lookup = {str(q): i for i, fold in enumerate(folds) for q in fold}
    row_fold = np.empty(len(qids), dtype=np.int16)
    for name, start, stop in blocks:
        row_fold[start:stop] = lookup[name]
    return [np.flatnonzero(row_fold == i) for i in range(len(folds))]


def checked_params(params, threads, seed):
    bounds = {'num_leaves': (2, 255), 'min_data_in_leaf': (1, 100000),
              'bagging_freq': (0, 100), 'max_bin': (2, 255),
              'lambdarank_truncation_level': (1, 1000), 'max_depth': (-1, 32),
              'learning_rate': (0, 1), 'feature_fraction': (0, 1),
              'bagging_fraction': (0, 1), 'lambda_l1': (0, 1e6),
              'lambda_l2': (0, 1e6), 'min_gain_to_split': (0, 1e6)}
    integers = {'num_leaves', 'min_data_in_leaf', 'bagging_freq', 'max_bin',
                'lambdarank_truncation_level', 'max_depth'}
    if type(threads) is not int or not 1 <= threads <= 4 or type(seed) is not int:
        raise ValueError('one to four CPU threads and an integer seed are required')
    for key, value in params.items():
        if key not in bounds or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'uncontrolled parameter: {key}')
        low, high = bounds[key]
        if not math.isfinite(value) or not low <= value <= high or (key in integers and type(value) is not int):
            raise ValueError(f'invalid parameter: {key}')
        if key in {'learning_rate', 'feature_fraction', 'bagging_fraction'} and value == 0:
            raise ValueError(f'{key} must be positive')
        if key == 'max_depth' and value == 0:
            raise ValueError('max_depth must be positive or -1')
    return default_params(seed=seed, num_threads=threads, **params)


def run_trial(train, folds, *, fold, params, trees, out_dir, threads=4, seed=0,
              dev=None, export_trees=None):
    """Fit once to the largest fixed count and score exact model prefixes.

    CV reads only TRAIN. Final mode fits all TRAIN and reports DEV; the caller
    freezes export_trees from TRAIN CV before invoking final mode.
    """
    import lightgbm as lgb
    resolved = checked_params(params, threads, seed)
    if not trees or any(type(n) is not int or n < 1 for n in trees) or sorted(set(trees)) != trees:
        raise ValueError('trees must be unique increasing positive integers')
    if export_trees is None:
        export_trees = trees[-1]
    if type(export_trees) is not int or export_trees not in trees:
        raise ValueError('export_trees must be one of the fixed tree counts')
    rows = fold_rows(train[2], folds)
    if fold is None:
        if dev is None or set(train[2]).intersection(dev[2]):
            raise ValueError('final mode requires query-disjoint DEV')
        fitting, validation = train, dev
    else:
        if type(fold) is not int or not 0 <= fold < len(folds) or dev is not None:
            raise ValueError('CV requires a valid fold and no DEV input')
        mask = np.ones(len(train[0]), dtype=bool)
        mask[rows[fold]] = False
        fitting = tuple(a[mask] for a in train)
        validation = tuple(a[rows[fold]] for a in train)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {'fold': fold, 'params': resolved, 'requested_params': params,
              'seed': seed, 'threads': threads, 'early_stopping': False,
              'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'train_rows': len(fitting[0]), 'validation_rows': len(validation[0]),
              'train_queries': len(group_sizes(fitting[2])),
              'validation_queries': len(group_sizes(validation[2])),
              'preprocessing': 'none; raw features, no fitted standardizer',
              'split_roles': 'TRAIN query CV; no DEV read' if fold is not None else
                             'fit all TRAIN; DEV reporting only; exported count frozen from TRAIN CV'}
    dataset = lgb.Dataset(fitting[0], label=fitting[1], group=group_sizes(fitting[2]))
    # No valid_sets, early-stopping callback or validation-dependent training.
    model = lgb.train(resolved, dataset, num_boost_round=trees[-1])
    report['fit_seconds'] = time.perf_counter() - started
    model.save_model(str(out/'model.txt'), num_iteration=export_trees)
    if export_trees != trees[-1]:
        model.save_model(str(out/'sweep-model.txt'), num_iteration=trees[-1])
    reloaded = lgb.Booster(model_file=str(out/'model.txt'))
    report['curve'] = []
    per_query = {}
    for count in trees:
        scores = {}
        for name, data in [('train', fitting), ('validation', validation)]:
            pred = batched_predict(lambda x: model.predict(x, num_iteration=count, num_threads=threads), data[0])
            if count == export_trees:
                loaded = batched_predict(lambda x: reloaded.predict(x, num_threads=threads), data[0])
                if not np.array_equal(pred, loaded):
                    raise ValueError(f'staff-compatible reload changed {name} scores')
                if name == 'validation':
                    np.save(out/'validation-scores.npy', pred, allow_pickle=False)
            measured = evaluate_scores(pred, data[1], data[2])
            scores[name] = measured['aggregate']
            if name == 'validation':
                per_query[str(count)] = measured['per_query']
        report['curve'].append({'trees': count, **scores})
        print(json.dumps(report['curve'][-1]), flush=True)
    report.update(export_trees=export_trees, actual_exported_trees=reloaded.num_trees(),
                  reload_matches=True, elapsed_seconds=time.perf_counter()-started,
                  finished_at_utc=datetime.now(timezone.utc).isoformat(),
                  memory=process_memory(), status='complete',
                  artifact={'sha256': file_sha256(out/'model.txt'),
                            'size_bytes': (out/'model.txt').stat().st_size})
    (out/'validation-per-query.json').write_text(json.dumps(per_query, allow_nan=False)+'\n')
    (out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def summarize_cv(reports, folds=5):
    if len(reports) != folds or {r['fold'] for r in reports} != set(range(folds)):
        raise ValueError('one completed report for every CV fold is required')
    counts = [r['trees'] for r in reports[0]['curve']]
    if any(r['params'] != reports[0]['params'] or [c['trees'] for c in r['curve']] != counts for r in reports):
        raise ValueError('CV parameters and fixed tree counts must match across folds')
    return [{'trees': count, **summarize_folds([
        {'fold': r['fold'], 'train': r['curve'][index]['train'],
         'validation': r['curve'][index]['validation']} for r in reports])}
        for index, count in enumerate(counts)]


def choose_candidate(candidates, tolerance=.0005):
    """Use TRAIN CV only; prefer fewer leaf-rounds within a declared near tie."""
    if not candidates or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('nonempty candidates and a nonnegative tolerance are required')
    if any(not math.isfinite(c['ndcg']) or not 0 <= c['ndcg'] <= 1 for c in candidates):
        raise ValueError('invalid candidate metric')
    best = max(c['ndcg'] for c in candidates)
    eligible = [c for c in candidates if best - c['ndcg'] <= tolerance]
    return min(eligible, key=lambda c: (c['trees'] * c['params']['num_leaves'],
                                       c['trees'], c['params']['num_leaves'], c['id']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-config', required=True)
    ap.add_argument('--folds', required=True)
    ap.add_argument('--trial', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    config = json.loads(Path(args.data_config).read_text())
    spec = json.loads(Path(args.trial).read_text())
    folds = json.loads(Path(args.folds).read_text())
    sources = {}
    def load(name):
        item = config['data'][name]
        loaded = cache_split(item['path'], Path(config['cache_dir'])/name,
                             n_features=item['features'], expected_rows=item['rows'],
                             expected_sha256=item['sha256'])
        sources[name] = item['sha256']
        return loaded
    train = load('train')
    if 'source_sha256' in folds and folds['source_sha256'] != sources['train']:
        raise ValueError('query folds do not match the TRAIN source checksum')
    dev = load('dev') if spec['fold'] is None else None
    report = run_trial(train, folds['folds'], dev=dev, out_dir=args.out, **spec)
    report['input_sha256'] = sources
    report['fold_assignment_sha256'] = file_sha256(args.folds)
    (Path(args.out)/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
