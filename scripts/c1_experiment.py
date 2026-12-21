"""scripts/c1_experiment.py -- does adding within-query features help the Track C1 recipe?

Runs the unchanged recipe fit (submission/recipe.py::_fit_recipe, 4 threads) on an 80/20
query split of released TRAIN, then scores released DEV (never seen by the fit or its
early stopping). Variant 'raw' is the current recipe; other variants transform every
query with submission/query_features.py first, exactly as ranking.py does at inference.

    python scripts/c1_experiment.py --mode raw_rank_minmax --queries 6000 --out runs/c1/rrm
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import robustness_bench as rb  # noqa: E402
import robust_train as rt  # noqa: E402
from submission import recipe  # noqa: E402
from submission.query_features import query_feature_names  # noqa: E402


def subset(X, y, groups, idx):
    bounds = np.r_[0, np.cumsum(groups)]
    rows = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in idx])
    return X[rows], y[rows], groups[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='raw')
    ap.add_argument('--queries', type=int, default=6000, help='TRAIN queries to use (smaller = small-data regime)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X, y, groups = rt.load_train()
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(groups))[:args.queries]
    cut = int(0.8 * len(order))
    tr, va = np.sort(order[:cut]), np.sort(order[cut:])
    Xt, yt, gt = subset(X, y, groups, tr)
    Xv, yv, gv = subset(X, y, groups, va)
    del X
    Xd, yd, od = rb.load_dev()

    t0 = time.time()
    if args.mode != 'raw':
        Xt, Xv = rt.to_mode(Xt, gt, args.mode), rt.to_mode(Xv, gv, args.mode)
    transform_s = time.time() - t0
    t1 = time.time()
    if args.mode == 'raw':
        booster = recipe._fit_recipe((Xt, yt, gt), (Xv, yv, gv), seed=args.seed)
    else:
        # Same fit, with the reserved feature names so ranking.py re-applies the transform.
        import lightgbm as lgb
        width = Xt.shape[1]
        params, rounds = recipe._recipe_parameters(len(yt), width, args.seed, recipe._PROFILE)
        names = query_feature_names(width // {'rank': 1, 'rank_minmax': 2, 'raw_rank': 2,
                                              'raw_rank_minmax': 3}[args.mode], args.mode)
        train_set = lgb.Dataset(Xt, label=yt, group=gt, feature_name=names)
        valid_set = lgb.Dataset(Xv, label=yv, group=gv, reference=train_set)
        booster = lgb.train(params, train_set, num_boost_round=rounds, valid_sets=[valid_set],
                            valid_names=['validation'], feval=recipe._make_ndcg_evaluator(yv, gv),
                            callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)])
    fit_s = time.time() - t1
    Xm = rt.to_mode(Xd, np.diff(od), args.mode)
    pred = booster.predict(Xm, num_iteration=booster.best_iteration or None, num_threads=4)
    ndcg = float(rb.ndcg10(pred, yd, od).mean())
    result = {'mode': args.mode, 'queries': args.queries, 'seed': args.seed, 'dev_ndcg@10': ndcg,
              'best_iteration': booster.best_iteration, 'fit_seconds': fit_s, 'transform_seconds': transform_s,
              'train_rows': int(len(yt))}
    print(json.dumps(result))
    with open(os.path.join(args.out, 'result.json'), 'w') as f:
        json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
