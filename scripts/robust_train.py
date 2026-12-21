"""scripts/robust_train.py -- train TRAIN-only LambdaMART variants and score them on
clean and perturbed DEV (exploratory; see scripts/robustness_bench.py).

Strategies (applied to the TRAIN gradient data only):
  none          plain fit on raw features
  no_singles    features 126-136 zeroed in training (the model cannot use them)
  aug_singles   every training query appears twice: once as-is, once with 126-136 zeroed
  aug_noise     every training query appears twice: once as-is, once with x*(1+s*eps) noise

    python scripts/robust_train.py --strategy aug_singles --out runs/robust-train/aug_singles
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
from submission.query_features import query_feature_names, transform_query_features  # noqa: E402


def to_mode(X, groups, mode):
    """Apply the runtime query-feature transform per query (identical to submission/ranking.py)."""
    if mode == 'raw':
        return X
    bounds = np.r_[0, np.cumsum(groups)]
    out = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        block = transform_query_features(X[a:b], mode)
        if out is None:
            out = np.empty((len(X), block.shape[1]), dtype=np.float32)
        out[a:b] = block
    return out

TRAIN_CACHE = os.environ.get('A3_TRAIN_CACHE', os.path.join(ROOT, '.cache', 'part5-web10k-v1', 'train'))
SINGLES = list(range(125, 136))
# Components of the best-fitting C2 mixtures (scripts/robustness_fit.py after portal #401/#403/#405).
EVAL_CONFIGS = ['clean', 'gauss_rel2:0.7', 'gauss_rel:0.8', 'gauss_rel2:1.0', 'lognorm:0.8',
                'shift_global:0.3', 'shift_global:0.5', 'shift_global:1.0', 'scale_query:1.0', 'scale_query:2.0',
                'scale_global:1.0', 'singles_impute:query_mean', 'clip_q:0.5', 'cell_zero:0.5', 'gauss_sd:0.1',
                # Components of the refit after portal #417/#420/#423 (scripts/robustness_bench.py --zoo2).
                'field_drop:singles', 'lognorm:0.5', 'gauss_nonneg:0.5', 'text_noise:0.8', 'clip_q:0.75']


def load_train():
    X = np.load(os.path.join(TRAIN_CACHE, 'X.npy'))
    y = np.load(os.path.join(TRAIN_CACHE, 'y.npy')).astype(np.int64)
    q = np.load(os.path.join(TRAIN_CACHE, 'qids.npy'), allow_pickle=True)
    starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    return X, y, np.diff(np.r_[starts, len(q)])


def build_copies(X, y, groups, specs, seed):
    """Original data plus one augmented copy per spec: 'noise:<sigma>' or 'singles'."""
    rng = np.random.default_rng(seed)
    parts = [X]
    for spec in specs:
        kind, _, value = spec.partition(':')
        if kind == 'noise':
            parts.append(X * (1 + float(value) * rng.standard_normal(X.shape, dtype=np.float32)))
        elif kind == 'singles':
            copy = X.copy()
            copy[:, SINGLES] = 0
            parts.append(copy)
        elif kind == 'singles_qmean':
            # The 11 query-independent features replaced by their per-query mean (no doc-level signal).
            starts = np.r_[0, np.cumsum(groups)[:-1]]
            means = np.add.reduceat(X[:, SINGLES].astype(np.float64), starts, axis=0) / groups[:, None]
            copy = X.copy()
            copy[:, SINGLES] = np.repeat(means, groups, axis=0).astype(np.float32)
            parts.append(copy)
        else:
            raise ValueError(spec)
    n = len(parts)
    return np.concatenate(parts), np.tile(y, n), np.tile(groups, n)


def build_training(X, y, groups, strategy, strength, seed, copies=None):
    if copies:
        return build_copies(X, y, groups, copies, seed)
    rng = np.random.default_rng(seed)
    if strategy in ('none', 'copies'):  # 'copies' with no copies listed = plain fit
        return X, y, groups
    if strategy == 'no_singles':
        X2 = X.copy()
        X2[:, SINGLES] = 0
        return X2, y, groups
    if strategy == 'aug_singles':
        copy = X.copy()
        copy[:, SINGLES] = 0
    elif strategy == 'aug_noise':
        copy = X * (1 + strength * rng.standard_normal(X.shape, dtype=np.float32))
    else:
        raise ValueError(strategy)
    return np.concatenate([X, copy]), np.concatenate([y, y]), np.concatenate([groups, groups])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--strategy', default='copies')
    ap.add_argument('--copies', nargs='*', help="augmented copies, e.g. noise:0.8 noise:0.8 singles")
    ap.add_argument('--strength', type=float, default=0.8)
    ap.add_argument('--leaves', type=int, default=63)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--min-leaf', type=int, default=100)
    ap.add_argument('--trees', type=int, nargs='+', default=[200, 400, 800])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', default='raw', choices=['raw', 'rank', 'rank_minmax', 'raw_rank', 'raw_rank_minmax'],
                    help='feature representation; noise is applied to raw values before the transform')
    ap.add_argument('--feature-fraction', type=float, default=.8)
    ap.add_argument('--eval', nargs='+', default=None, help='override the DEV conditions scored (default EVAL_CONFIGS)')
    ap.add_argument('--eval-model', default=None,
                    help='skip training: score this existing model file (e.g. a merged seed ensemble)')
    ap.add_argument('--with-dev', action='store_true',
                    help='also fit on released DEV (final model; DEV scores become in-sample)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import lightgbm as lgb

    t0 = time.time()
    if args.eval_model:
        booster = lgb.Booster(model_file=args.eval_model)
        fit_seconds = 0.0
    else:
        booster, fit_seconds = fit(args, lgb, t0)
    evaluate(args, booster, fit_seconds)


def fit(args, lgb, t0):
    X, y, groups = load_train()
    if args.with_dev:
        Xd, yd, od = rb.load_dev()
        X, y, groups = np.concatenate([X, Xd]), np.concatenate([y, yd]), np.concatenate([groups, np.diff(od)])
        del Xd, yd
    X, y, groups = build_training(X, y, groups, args.strategy, args.strength, args.seed, args.copies)
    X = to_mode(X, groups, args.mode)
    params = {
        'objective': 'lambdarank', 'metric': 'None', 'learning_rate': args.lr, 'num_leaves': args.leaves,
        'min_data_in_leaf': args.min_leaf, 'lambda_l2': 10., 'feature_fraction': args.feature_fraction,
        'bagging_fraction': .8,
        'bagging_freq': 1, 'lambdarank_truncation_level': 20, 'max_bin': 255, 'num_threads': rb.THREADS,
        'deterministic': True, 'force_col_wise': True, 'seed': args.seed, 'verbose': -1,
    }
    names = query_feature_names(136, args.mode) if args.mode != 'raw' else 'auto'
    booster = lgb.train(params, lgb.Dataset(X, label=y, group=groups, feature_name=names),
                        num_boost_round=max(args.trees))
    fit_seconds = time.time() - t0
    model_path = os.path.join(args.out, 'model.txt')
    booster.save_model(model_path)
    del X, y
    return booster, fit_seconds


def evaluate(args, booster, fit_seconds):
    # A merged ensemble concatenates its parents' trees, so prefixes are meaningless: score it whole.
    prefixes = [None] if args.eval_model else args.trees
    Xd, yd, od = rb.load_dev()
    ctx = {'sd': Xd.std(axis=0).astype(np.float32), 'gid': rb.group_ids(od)}
    configs = {name: (fn, s, v) for name, fn, s, v in rb.configs()}
    results = {}
    for name in (args.eval or EVAL_CONFIGS):
        fn, strength, versions = configs[name]
        per_prefix = {t: [] for t in prefixes}
        for v in range(versions):
            if fn is None:
                Xp, yp, op = Xd, yd, od
            else:
                Xp, yp, op = fn(Xd, yd, od, np.random.default_rng(1000 * v + 7), strength, ctx)
            Xm = to_mode(Xp, np.diff(op), args.mode)
            for t in prefixes:
                scores = booster.predict(Xm, num_iteration=t, num_threads=rb.THREADS)
                per_prefix[t].append(float(rb.ndcg10(scores, yp, op).mean()))
        results[name] = {(str(t) if t else 'all'): float(np.mean(vals)) for t, vals in per_prefix.items()}
        print(name, {t: round(v, 4) for t, v in results[name].items()}, flush=True)
    with open(os.path.join(args.out, 'result.json'), 'w') as f:
        json.dump({'args': vars(args), 'fit_seconds': fit_seconds, 'dev': results}, f, indent=1)


if __name__ == '__main__':
    main()
