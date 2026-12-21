"""scripts/cv_robust.py -- grouped 5-fold CV (assignment Section 4.3) for the report.

One fold per call. Splits come from harness.cv.grouped_kfold(qids, k=5, seed=0), so all
documents of a query share a fold. The model trains on the other four folds with a fixed
tree count (no early stopping on the reported fold) and is scored, at every tree prefix, on
  * the four training folds (clean, original rows only),
  * the held-out fold (clean),
  * the held-out fold with two perturbations that matched portal C2 (scripts/robustness_bench.py).

Configs:
  plain  raw 136 features, no augmentation (reference LambdaMART)
  final  raw+rank+min-max features, copies noise:0.5 noise:1.0 singles singles_qmean (final recipe)

    python scripts/cv_robust.py --config final --fold 0 --out runs/cv-robust/final_f0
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

import robust_train as rt  # noqa: E402
import robustness_bench as rb  # noqa: E402
from harness.cv import grouped_kfold  # noqa: E402
from submission.query_features import query_feature_names, transform_grouped  # noqa: E402

CONFIGS = {
    'plain': {'mode': 'raw', 'copies': []},
    'final': {'mode': 'raw_rank_minmax', 'copies': ['noise:0.5', 'noise:1.0', 'singles', 'singles_qmean']},
}
PERTURB = ['singles_impute:query_mean', 'gauss_rel:0.8']


def subset(X, y, qid, rows):
    q = qid[rows]
    starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    return X[rows], y[rows], np.diff(np.r_[starts, len(q)])


def transform(X, groups, mode):
    return X if mode == 'raw' else transform_grouped(X, groups, mode)


def ndcg_at(booster, X, y, groups, trees):
    offsets = np.r_[0, np.cumsum(groups)]
    return {str(t): float(rb.ndcg10(booster.predict(X, num_iteration=t, num_threads=rb.THREADS), y, offsets).mean())
            for t in trees}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', choices=list(CONFIGS), required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--trees', type=int, nargs='+', default=[200, 400, 800, 1200, 1600, 2000])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import lightgbm as lgb
    cfg = CONFIGS[args.config]

    X, y, groups = rt.load_train()
    qid = np.repeat(np.arange(len(groups)), groups)
    train_rows, val_rows = grouped_kfold(qid, k=5, seed=0)[args.fold]
    Xt, yt, gt = subset(X, y, qid, train_rows)
    Xv, yv, gv = subset(X, y, qid, val_rows)
    del X

    t0 = time.time()
    Xa, ya, ga = rt.build_copies(Xt, yt, gt, cfg['copies'], seed=0) if cfg['copies'] else (Xt, yt, gt)
    Xa = transform(Xa, ga, cfg['mode'])
    params = {
        'objective': 'lambdarank', 'metric': 'None', 'learning_rate': 0.05, 'num_leaves': 63,
        'min_data_in_leaf': 100, 'lambda_l2': 10., 'feature_fraction': .8, 'bagging_fraction': .8,
        'bagging_freq': 1, 'lambdarank_truncation_level': 20, 'max_bin': 255, 'num_threads': rb.THREADS,
        'deterministic': True, 'force_col_wise': True, 'seed': 0, 'verbose': -1,
    }
    names = query_feature_names(136, cfg['mode']) if cfg['mode'] != 'raw' else 'auto'
    booster = lgb.train(params, lgb.Dataset(Xa, label=ya, group=ga, feature_name=names),
                        num_boost_round=max(args.trees))
    fit_s = time.time() - t0
    del Xa, ya

    result = {'config': args.config, 'fold': args.fold, 'train_queries': int(len(gt)), 'val_queries': int(len(gv)),
              'fit_seconds': fit_s,
              'train': ndcg_at(booster, transform(Xt, gt, cfg['mode']), yt, gt, args.trees),
              'val': ndcg_at(booster, transform(Xv, gv, cfg['mode']), yv, gv, args.trees)}
    offsets = np.r_[0, np.cumsum(gv)]
    ctx = {'sd': Xv.std(axis=0).astype(np.float32), 'gid': rb.group_ids(offsets)}
    configs = {name: (fn, s) for name, fn, s, _ in rb.configs()}
    for name in PERTURB:
        fn, strength = configs[name]
        Xp, yp, op = fn(Xv, yv, offsets, np.random.default_rng(7), strength, ctx)
        result['val_' + name] = ndcg_at(booster, transform(Xp, np.diff(op), cfg['mode']), yp, np.diff(op), args.trees)
    print(json.dumps(result))
    with open(os.path.join(args.out, 'result.json'), 'w') as f:
        json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
