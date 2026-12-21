"""scripts/c1_timing.py -- worst-case wall time of submission/recipe.py::train.

Builds a wide synthetic benchmark from released MSLR TRAIN/DEV rows: the 136 real
columns plus noisy copies up to --width columns, about --rows training rows (whole
queries), written as SVMLight text. Then times recipe.train end to end (parse, fit,
save) and checks the saved model through prepare()/rerank_with_ltr().

    python scripts/c1_timing.py --rows 500000 --width 300 --out /tmp/c1-timing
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


def widen(X, width, rng):
    extra = width - X.shape[1]
    cols = rng.integers(0, X.shape[1], extra)
    copies = X[:, cols] * (1 + 0.3 * rng.standard_normal((len(X), extra), dtype=np.float32))
    return np.concatenate([X, copies], axis=1)


def write_svmlight(path, X, y, groups):
    qids = np.repeat(np.arange(len(groups)), groups)
    idx = np.arange(1, X.shape[1] + 1)
    with open(path, 'w') as f:
        for row, label, q in zip(X, y, qids):
            f.write(f'{label} qid:{q} ' + ' '.join(f'{i}:{v:.6g}' for i, v in zip(idx, row)) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=int, default=500000)
    ap.add_argument('--width', type=int, default=300)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    X, y, groups = rt.load_train()
    keep = int(np.searchsorted(np.cumsum(groups), args.rows)) + 1
    n = int(np.cumsum(groups)[keep - 1])
    X, y, groups = widen(X[:n], args.width, rng), y[:n], groups[:keep]
    Xd, yd, od = rb.load_dev()
    vq = 1000
    vn = int(od[vq])
    t = time.time()
    write_svmlight(os.path.join(args.out, 'train.txt'), X, y, groups)
    write_svmlight(os.path.join(args.out, 'vali.txt'), widen(Xd[:vn], args.width, rng), yd[:vn], np.diff(od[:vq + 1]))
    write_s = time.time() - t
    del X

    from submission import recipe, ranking
    t = time.time()
    recipe.train(os.path.join(args.out, 'train.txt'), os.path.join(args.out, 'vali.txt'),
                 os.path.join(args.out, 'model.txt'), seed=0)
    train_s = time.time() - t
    ranking.prepare(os.path.join(args.out, 'model.txt'))
    sample = widen(Xd[:int(od[1])], args.width, rng)
    ids = [f'd{i}' for i in range(len(sample))]
    t = time.time()
    ranked = ranking.rerank_with_ltr('q', ids, dict(zip(ids, sample.tolist())), 10)
    result = {'rows': n, 'width': args.width, 'mode': recipe._feature_mode(n, args.width),
              'write_seconds': write_s, 'train_seconds': train_s, 'rerank_seconds': time.time() - t,
              'schema': list(ranking._FEATURE_SCHEMA), 'returned': len(ranked)}
    print(json.dumps(result))
    os.remove(os.path.join(args.out, 'train.txt'))


if __name__ == '__main__':
    main()
