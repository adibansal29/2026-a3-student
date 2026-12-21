"""scripts/robustness_fit.py -- explain portal C2 with single perturbations or two-way mixtures.

Reads zoo bench rows (scripts/robustness_bench.py --zoo). Each row has DEV scores for
the five TRAIN-only portal models plus the robust-training zoo. Known portal points:
the five old models, and #401 through its TRAIN-only twin t_mixhedge (the portal model
also fit DEV, so its C2 is assumed slightly higher: TWIN_GAIN).

For every config, and every mixture w*a + (1-w)*b, fit one offset (DEV minus C2) and
report the RMSE over all known points. Offsets outside a plausible band are rejected.

    python scripts/robustness_fit.py runs/robustness-bench/zoo.jsonl [extra portal points as label=c2 ...]
"""
import json
import sys
from itertools import combinations

import numpy as np

OLD = ['#133 100x15', '#182 600x15', '#153 400x63', '#158 800x63', '#150 1600x63']
OLD_C2 = [.3581, .3605, .3514, .3459, .3408]
TWIN_GAIN = 0.0            # #403 (TRAIN+DEV) scored below its TRAIN-only cousin #405, so assume no gain
OFFSET_BAND = (0.005, 0.025)
WEIGHTS = np.round(np.arange(0.1, 1.0, 0.1), 2)


def main(path, extra):
    rows = [json.loads(line) for line in open(path)]
    known = dict(zip(OLD, OLD_C2))
    known['t_mixhedge'] = 0.3838 - TWIN_GAIN
    for item in extra:                       # e.g. t_aug_noise=0.39 for a later TRAIN-only probe
        label, value = item.split('=')
        known[label] = float(value)
    labels = list(known)
    target = np.array([known[k] for k in labels])
    zoo = [k for k in rows[0]['scores'] if k not in OLD]
    S = {r['config']: np.array([r['scores'][k] for k in labels]) for r in rows}
    Z = {r['config']: np.array([r['scores'][k] for k in zoo]) for r in rows}

    fits = []

    def consider(name, s, z):
        offset = float(np.mean(s - target))
        if not OFFSET_BAND[0] <= offset <= OFFSET_BAND[1]:
            return
        resid = s - offset - target
        fits.append((float(np.sqrt(np.mean(resid ** 2))), name, offset, resid, z - offset))

    names = list(S)
    for a in names:
        consider(a, S[a], Z[a])
    for a, b in combinations(names, 2):
        for w in WEIGHTS:
            consider(f'{w:.1f}*{a} + {1 - w:.1f}*{b}', w * S[a] + (1 - w) * S[b], w * Z[a] + (1 - w) * Z[b])
    fits.sort(key=lambda f: f[0])

    print('known points:', {k: round(v, 4) for k, v in known.items()})
    print(f"\n{'rmse':>7s} {'offset':>7s}  config  | residuals per known point | predicted C2 for zoo models")
    for rmse, name, offset, resid, zpred in fits[:40]:
        print(f'{rmse:7.4f} {offset:+7.4f}  {name}')
        print('         resid ' + ' '.join(f'{r:+.4f}' for r in resid))
        print('         pred  ' + ' '.join(f'{k}={p:.4f}' for k, p in zip(zoo, zpred)))
    print('\nsingle configs only:')
    for rmse, name, offset, resid, zpred in [f for f in fits if '*' not in f[1]][:12]:
        print(f'{rmse:7.4f} {offset:+7.4f}  {name:30s} t_mixhedge resid {resid[labels.index("t_mixhedge")]:+.4f}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
