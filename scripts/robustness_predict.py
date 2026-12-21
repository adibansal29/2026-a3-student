"""scripts/robustness_predict.py -- predicted portal C2 for newly trained models.

1. Fit single configs and two-way mixtures to the known portal points (as in
   scripts/robustness_fit.py), keeping fits whose configs the new models were scored on.
2. For each model result.json (scripts/robust_train.py) and tree prefix, predict
   C2 = w*s_a + (1-w)*s_b - offset under each of the top K fits, and report the mean,
   min and max across fits. A good model is high on the mean AND the min.

    python scripts/robustness_predict.py runs/robustness-bench/zoo.jsonl runs/robust-train/*/result.json
"""
import json
import os
import sys
from itertools import combinations

import numpy as np

OLD = ['#133 100x15', '#182 600x15', '#153 400x63', '#158 800x63', '#150 1600x63']
KNOWN = dict(zip(OLD, [.3581, .3605, .3514, .3459, .3408]))
KNOWN.update({'t_aug_noise': .3828, 't_mixhedge': .3838})
# TRAIN-only twins of portal #423 / #417 / #420 (scripts/robustness_bench.py --zoo2).
KNOWN.update({'t_rrm_hedge_1200': .3950, 't_rrm_hedge_1600': .3920, 't_rm_hedge_1600': .3856})
OFFSET_BAND = (0.0, 0.03)
TOP_K = 30


def fits_for(rows, allowed):
    labels = [k for k in KNOWN if k in rows[0]['scores']]   # portal-known models scored in this bench file
    target = np.array([KNOWN[k] for k in labels])
    S = {r['config']: np.array([r['scores'][k] for k in labels]) for r in rows if r['config'] in allowed}
    out = []

    def consider(parts, s):
        offset = float(np.mean(s - target))
        if OFFSET_BAND[0] <= offset <= OFFSET_BAND[1]:
            out.append((float(np.sqrt(np.mean((s - offset - target) ** 2))), parts, offset))
    for a in S:
        consider([(a, 1.0)], S[a])
    for a, b in combinations(S, 2):
        for w in np.round(np.arange(0.1, 1.0, 0.1), 2):
            consider([(a, w), (b, 1 - w)], w * S[a] + (1 - w) * S[b])
    return sorted(out, key=lambda f: f[0])[:TOP_K]


def main(zoo_path, result_paths):
    rows = [json.loads(line) for line in open(zoo_path)]
    results = {}
    for path in result_paths:
        r = json.load(open(path))
        results[os.path.basename(os.path.dirname(path))] = r['dev']
    allowed = set.intersection(*(set(d) for d in results.values()))
    fits = fits_for(rows, allowed)
    print(f'{len(fits)} fits over configs scored by every model; best rmse {fits[0][0]:.4f}, worst kept {fits[-1][0]:.4f}')
    for rmse, parts, offset in fits[:5]:
        print(f'  {rmse:.4f}  ' + ' + '.join(f'{w:.1f}*{c}' for c, w in parts) + f'  offset {offset:+.4f}')
    table = []
    for name, dev in results.items():
        for prefix in dev['clean']:
            preds = [sum(w * dev[c][prefix] for c, w in parts) - offset for _, parts, offset in fits]
            table.append((np.mean(preds), np.min(preds), np.max(preds), name, prefix, dev['clean'][prefix]))
    print(f"\n{'model':22s} {'trees':>5s} {'clean':>6s} {'C2 mean':>8s} {'min':>7s} {'max':>7s}")
    for mean, lo, hi, name, prefix, clean in sorted(table, reverse=True):
        print(f'{name:22s} {prefix:>5s} {clean:6.4f} {mean:8.4f} {lo:7.4f} {hi:7.4f}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
