"""scripts/robustness_report.py -- rank bench configs by how well they reproduce portal C2.

A good match has: the same ordering as C2 (Spearman near 1), the same spread
(slope near 1, small centered RMSE), and a plausible level. DEV runs about
.015 above held-out for the neural models (P dev vs held-out), so a perturbed
DEV mean around C2 + .015 is the expected level.

    python scripts/robustness_report.py runs/robustness-bench/primary.jsonl
"""
import json
import sys

EXPECTED_OFFSET = 0.015


def main(path, top=25):
    rows = [json.loads(line) for line in open(path)]
    models = list(rows[0]['scores'])
    for row in rows:
        # Penalize level mismatch lightly: ordering/spread matter most.
        row['fit'] = row['rmse_centered'] + 0.25 * abs(row['offset'] - EXPECTED_OFFSET)
    print(f"{'config':30s} {'rho':>5s} {'slope':>6s} {'rmse_c':>7s} {'offset':>7s} {'fit':>7s}  " +
          ' '.join(f'{m[:12]:>12s}' for m in models))
    for row in sorted(rows, key=lambda r: r['fit'])[:top]:
        print(f"{row['config']:30s} {row['spearman']:+5.2f} {row['slope']:+6.2f} {row['rmse_centered']:7.4f} "
              f"{row['offset']:+7.4f} {row['fit']:7.4f}  " +
              ' '.join(f"{row['scores'][m]:12.4f}" for m in models))
    print('\nbest strength per family (by fit):')
    best = {}
    for row in rows:
        fam = row['config'].split(':')[0]
        if fam not in best or row['fit'] < best[fam]['fit']:
            best[fam] = row
    for fam, row in sorted(best.items(), key=lambda kv: kv[1]['fit']):
        print(f"  {row['config']:30s} rho={row['spearman']:+.2f} slope={row['slope']:+.2f} "
              f"rmse_c={row['rmse_centered']:.4f} offset={row['offset']:+.4f}")


if __name__ == '__main__':
    main(sys.argv[1], *(int(a) for a in sys.argv[2:3]))
