"""scripts/train_pairwise_noise.py -- Track P experiment: input-noise regularized bounded heads.

Trains one bounded-input pairwise head exactly as scripts/train_bounded_pairwise.py
(TRAIN fit, clip=5 standardized inputs, mixed query-batched sampling, DEV checkpoint
selection), optionally with Gaussian input noise during training. Exports the staff-format
artifact and scores it on DEV through the pristine harness.neural.load_scorer.

    python scripts/train_pairwise_noise.py --seed 0 --input-noise 0.2 --out runs/p-noise/s0_n0.2
    python scripts/train_pairwise_noise.py --merge runs/p-noise/*/pairwise_model.pt --out runs/p-noise/mean
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import robust_train as rt  # noqa: E402
import robustness_bench as rb  # noqa: E402
from harness.neural import load_scorer, save_scorer  # noqa: E402
from scripts.train_bounded_pairwise import merge_bounded_models, train_bounded_model  # noqa: E402

COMMON = {'hidden': 64, 'epochs': 32, 'patience': 6, 'queries_per_batch': 8, 'lr': 0.001,
          'pairs_per_query': 300, 'top_k': 20, 'top_fraction': 0.5, 'metric_weight': 0.5}


def as_triple(X, y, groups):
    return X, y, np.repeat(np.arange(len(groups)), groups).astype(str)


def dev_ndcg(path):
    Xd, yd, od = rb.load_dev()
    scores = load_scorer(path)(Xd)
    per_query = rb.ndcg10(np.asarray(scores, dtype=np.float64), yd, od)
    half = len(per_query) // 2
    return float(per_query.mean()), float(per_query[:half].mean()), float(per_query[half:].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--input-noise', type=float, default=0.)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--merge', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'pairwise_model.pt')
    t0 = time.time()
    if args.merge:
        net, std = merge_bounded_models(args.merge)
        save_scorer(path, net, std)
        info = {'parents': args.merge}
    else:
        X, y, groups = rt.load_train()
        Xd, yd, od = rb.load_dev()
        train = as_triple(X, y, groups)
        dev = (Xd, yd, np.char.add('d', np.repeat(np.arange(len(od) - 1), np.diff(od)).astype(str)))
        options = dict(COMMON, hidden=args.hidden)
        net, std, history, _ = train_bounded_model(train, dev, seed=args.seed, clip=5.0,
                                                   input_noise=args.input_noise, **options)
        save_scorer(path, net, std)
        info = {'seed': args.seed, 'input_noise': args.input_noise, 'hidden': args.hidden,
                'best_epoch': max(history, key=lambda r: r.get('validation_ndcg@10', r.get('dev_ndcg@10', -1)))}
    mean, first, second = dev_ndcg(path)
    info.update({'dev_ndcg@10': mean, 'dev_half1': first, 'dev_half2': second, 'seconds': time.time() - t0})
    print(json.dumps(info))
    with open(os.path.join(args.out, 'result.json'), 'w') as f:
        json.dump(info, f, indent=1, default=str)


if __name__ == '__main__':
    main()
