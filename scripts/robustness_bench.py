"""scripts/robustness_bench.py -- exploratory local C2 robustness bench.

Applies candidate perturbations to the released DEV split and scores saved
LightGBM models whose portal C2 score is known. The question: which kind of
perturbation makes local scores line up with the portal's C2 ordering?

Uses the released DEV split only (never held-out data). Not part of grading.

    python scripts/robustness_bench.py --out runs/robustness-bench
    python scripts/robustness_bench.py --out runs/robustness-bench --secondary --only <config names>
"""
import argparse
import json
import os
import sys
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.feature_names import FIELDS, GROUPS  # noqa: E402
from submission.query_features import infer_query_feature_mode, transform_grouped  # noqa: E402

PARENT = os.environ.get('A3_ZIP_DIR', os.path.dirname(ROOT))
DEV_CACHE = os.environ.get('A3_DEV_CACHE', os.path.join(ROOT, '.cache', 'part5-web10k-v1', 'dev'))

# TRAIN-only trees: DEV is unseen by these, so perturbed DEV is a fair proxy.
# (label, zip in the parent folder, portal B, portal C2)
PRIMARY = [
    ('#133 100x15', 'a3-submission-105.zip', .4613, .3581),
    ('#182 600x15', 'a3-submission-before-part11-20261019T193847Z.zip', .4720, .3605),
    ('#153 400x63', 'a3-submission-400-trees.zip', .4807, .3514),
    ('#158 800x63', 'a3-submission-800-trees.zip', .4827, .3459),
    ('#150 1600x63', 'a3-submission-before-pre9-20261019T135038Z.zip', .4823, .3408),
]
# TRAIN+DEV trees: DEV is in-sample, so only paired contrasts mean anything.
SECONDARY = [
    ('#224 raw 1800x31', 'a3-submission-alternative.zip', .5349, .3561),
    ('#263 rank 1800x31', 'a3-submission-c2-ranks.zip', .5311, .3637),
    ('#221 rawrank 600', 'a3-submission-conservative.zip', .5297, .3670),
    ('#241 rawrank 3000', 'a3-submission.zip', .6280, .3656),
    ('#260 rawrank bag', 'a3-submission-c2-regularized.zip', .5776, .3667),
    ('#267 dist 6000', 'a3-submission-c2-distance.zip', .6342, .3669),
    ('#285 dist 9600', 'a3-submission-c2-training.zip', .5751, .3682),
    ('#283 dist 12000', 'a3-submission-c2-training-bestcv.zip', .6519, .3667),
    ('#353 qstats', 'a3-submission-c2-query-stats-safe.zip', .6391, .3682),
    ('#358 symmetric', 'a3-submission-c2-symmetric.zip', .6416, .3676),
]

# TRAIN-only robust-training models (scripts/robust_train.py), relative to A3_ZOO_DIR.
# Portal C2 is known only through their TRAIN+DEV twins, so they carry None here.
ZOO = [
    ('t_none', 'none'), ('t_no_singles', 'no_singles'), ('t_aug_noise', 'aug_noise'), ('t_n2', 'n2'),
    ('t_nmix', 'nmix'), ('t_nhedge', 'nhedge'), ('t_mixhedge', 't_mixhedge'),
]
ZOO_DIR = os.environ.get('A3_ZOO_DIR', os.path.join(ROOT, 'runs', 'robust-train'))
# Second zoo: query-feature models whose TRAIN+DEV twins were graded (#417/#420/#423), plus controls.
# Paths are model files relative to ZOO_DIR (prefix copies saved as model_<trees>.txt).
ZOO2 = [
    ('t_rrm_hedge_1200', 'e_rrm_mixhedge/model_1200.txt'), ('t_rrm_hedge_1600', 'e_rrm_mixhedge/model.txt'),
    ('t_rm_hedge_1600', 'e_rm_mixhedge_ff5/model.txt'), ('t_rrm_mix_1200', 'e_rrm_mix/model.txt'),
    ('t_rm_mix_1200', 'e_rm_mix_ff5/model.txt'), ('t_rm_none_1200', 'e_rm_none/model.txt'),
    ('t_raw_mix_1200', 'e_raw_mix/model.txt'),
]

THREADS = int(os.environ.get('NCPUS') or max(1, (os.cpu_count() or 4) - 2))  # PBS sets NCPUS
DISCOUNT = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))


# ----------------------------------------------------------------------------- data and models

def load_dev():
    X = np.load(os.path.join(DEV_CACHE, 'X.npy'))
    y = np.load(os.path.join(DEV_CACHE, 'y.npy')).astype(np.int64)
    q = np.load(os.path.join(DEV_CACHE, 'qids.npy'), allow_pickle=True)
    starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    offsets = np.r_[starts, len(q)].astype(np.int64)
    return X, y, offsets


def group_ids(offsets):
    return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))


class Ranker:
    def __init__(self, label, zip_name, portal_b, portal_c2):
        import lightgbm as lgb
        if zip_name.endswith('.txt'):
            with open(zip_name) as f:
                text = f.read()
        else:
            with zipfile.ZipFile(os.path.join(PARENT, zip_name)) as archive:
                text = archive.read('submission/model.txt').decode()
        self.label, self.zip_name, self.portal_b, self.portal_c2 = label, zip_name, portal_b, portal_c2
        self.booster = lgb.Booster(model_str=text)
        self.mode, self.width = infer_query_feature_mode(self.booster.feature_name())

    def predict(self, X, offsets, cache=None):
        """Same transform path as submission/ranking.py, batched over queries.

        transform_grouped is bit-identical to the per-query runtime transform. `cache`
        shares one transformed matrix per mode across models scoring the same data.
        """
        if X.shape[1] < self.width:
            X = np.pad(X, ((0, 0), (0, self.width - X.shape[1])))
        X = X[:, :self.width]
        if self.mode != 'raw':
            key = (self.mode, self.width)
            if cache is None or key not in cache:
                transformed = transform_grouped(X, np.diff(offsets), self.mode)
                if cache is None:
                    return self.booster.predict(transformed, num_threads=THREADS)
                cache[key] = transformed
            X = cache[key]
        return self.booster.predict(X, num_threads=THREADS)


def ndcg10(scores, y, offsets):
    """Per-query nDCG@10 matching harness.metrics: gain 2^l-1, log2 discount,
    zero-relevance queries score 0, ties keep candidate order."""
    gains = np.exp2(y.astype(np.float64)) - 1
    out = np.zeros(len(offsets) - 1)
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        g = gains[a:b]
        ideal = np.sort(g)[::-1][:10]
        idcg = float(ideal @ DISCOUNT[:len(ideal)])
        if idcg <= 0:
            continue
        top = np.argsort(-scores[a:b], kind='stable')[:10]
        out[i] = float(g[top] @ DISCOUNT[:len(top)]) / idcg
    return out


# ----------------------------------------------------------------------------- perturbations
# Each takes (X, y, offsets, rng, strength, ctx) and returns (X, y, offsets).
# X is never modified in place.

def field_columns(field):
    if field == 'singles':
        return list(range(125, 136))
    fi = FIELDS.index(field)
    return [5 * g + fi for g in range(len(GROUPS))]


def p_gauss_rel(X, y, o, rng, s, ctx):
    return X * (1 + s * rng.standard_normal(X.shape, dtype=np.float32)), y, o


def p_gauss_sd(X, y, o, rng, s, ctx):
    return X + s * ctx['sd'] * rng.standard_normal(X.shape, dtype=np.float32), y, o


def p_cell_zero(X, y, o, rng, s, ctx):
    return np.where(rng.random(X.shape, dtype=np.float32) < s, np.float32(0), X), y, o


def p_col_zero(X, y, o, rng, s, ctx):
    X2 = X.copy()
    X2[:, rng.choice(X.shape[1], int(s), replace=False)] = 0
    return X2, y, o


def p_col_shuffle(X, y, o, rng, s, ctx):
    """k random columns, each independently shuffled across docs within each query."""
    X2, gid = X.copy(), ctx['gid']
    for c in rng.choice(X.shape[1], int(s), replace=False):
        X2[:, c] = X[np.lexsort((rng.random(len(gid)), gid)), c]
    return X2, y, o


def p_cell_swap(X, y, o, rng, s, ctx):
    """Each cell replaced, with prob s, by the same column's value from a random DEV row."""
    mask = rng.random(X.shape, dtype=np.float32) < s
    donor = X[rng.integers(0, len(X), len(X))]
    return np.where(mask, donor, X), y, o


def p_scale_global(X, y, o, rng, s, ctx):
    return X * np.exp(s * rng.standard_normal(X.shape[1])).astype(np.float32), y, o


def p_shift_global(X, y, o, rng, s, ctx):
    return X + (s * ctx['sd'] * rng.standard_normal(X.shape[1])).astype(np.float32), y, o


def p_scale_query(X, y, o, rng, s, ctx):
    factors = np.exp(s * rng.standard_normal((len(o) - 1, X.shape[1]))).astype(np.float32)
    return X * factors[ctx['gid']], y, o


def p_quant(X, y, o, rng, s, ctx):
    """Round every value to s significant digits."""
    a = np.abs(X.astype(np.float64))
    e = np.floor(np.log10(np.where(a > 0, a, 1)))
    f = 10.0 ** (int(s) - 1 - e)
    return (np.round(X * f) / f).astype(np.float32), y, o


def _subset(X, y, o, keep):
    counts = np.add.reduceat(keep.astype(np.int64), o[:-1])
    return X[keep], y[keep], np.r_[0, np.cumsum(counts)].astype(np.int64)


def p_doc_sub(X, y, o, rng, s, ctx):
    """Keep each doc with prob s (at least one per query)."""
    r = rng.random(len(y))
    keep = r < s
    for a, b in zip(o[:-1], o[1:]):
        if not keep[a:b].any():
            keep[a + int(np.argmin(r[a:b]))] = True
    return _subset(X, y, o, keep)


def p_bm25_top(X, y, o, rng, s, ctx):
    """Keep only the top-s docs by whole-document BM25 (feature 110)."""
    keep = np.zeros(len(y), bool)
    for a, b in zip(o[:-1], o[1:]):
        keep[a + np.argsort(-X[a:b, 109], kind='stable')[:int(s)]] = True
    return _subset(X, y, o, keep)


def p_field_drop(X, y, o, rng, s, ctx):
    X2 = X.copy()
    X2[:, field_columns(s)] = 0
    return X2, y, o


def p_group_drop(X, y, o, rng, s, ctx):
    X2 = X.copy()
    g = GROUPS.index(s)
    X2[:, 5 * g:5 * g + 5] = 0
    return X2, y, o


def p_label_noise(X, y, o, rng, s, ctx):
    """Control: replace labels with prob s by draws from the label marginal."""
    marginal = np.bincount(y, minlength=5) / len(y)
    y2 = np.where(rng.random(len(y)) < s, rng.choice(5, len(y), p=marginal), y)
    return X, y2, o


SINGLE_SETS = {
    'urlshape': [125, 126], 'links': [127, 128], 'rank': [129, 130], 'quality': [131, 132],
    'clicks': [133, 134, 135], 'noclicks': list(range(125, 133)), 'all': list(range(125, 136)),
}
SINGLE_SETS.update({name: [125 + i] for i, name in enumerate(
    ['slash', 'urllen', 'inlink', 'outlink', 'pagerank', 'siterank', 'qs1', 'qs2', 'qclick', 'uclick', 'dwell'])})
TEXT = list(range(0, 125))
SINGLES_ALL = list(range(125, 136))


def p_single_drop(X, y, o, rng, s, ctx):
    X2 = X.copy()
    X2[:, SINGLE_SETS[s]] = 0
    return X2, y, o


def _noise_cols(X, rng, s, cols):
    X2 = X.copy()
    X2[:, cols] = X[:, cols] * (1 + s * rng.standard_normal((len(X), len(cols)), dtype=np.float32))
    return X2


def p_singles_noise(X, y, o, rng, s, ctx):
    return _noise_cols(X, rng, s, SINGLES_ALL), y, o


def p_text_noise(X, y, o, rng, s, ctx):
    return _noise_cols(X, rng, s, TEXT), y, o


def p_singles_shuffle(X, y, o, rng, s, ctx):
    """Shuffle the chosen single features across docs within each query."""
    X2, gid = X.copy(), ctx['gid']
    for c in SINGLE_SETS[s]:
        X2[:, c] = X[np.lexsort((rng.random(len(gid)), gid)), c]
    return X2, y, o


def p_singles_impute(X, y, o, rng, s, ctx):
    """Replace all 11 singles with a constant: global DEV mean or per-query mean."""
    X2 = X.copy()
    if s == 'global_mean':
        X2[:, SINGLES_ALL] = X[:, SINGLES_ALL].mean(axis=0)
    else:
        sums = np.add.reduceat(X[:, SINGLES_ALL].astype(np.float64), o[:-1], axis=0)
        X2[:, SINGLES_ALL] = (sums / np.diff(o)[:, None])[ctx['gid']].astype(np.float32)
    return X2, y, o


def p_lognorm(X, y, o, rng, s, ctx):
    return X * np.exp(s * rng.standard_normal(X.shape, dtype=np.float32)), y, o


def p_uniform_rel(X, y, o, rng, s, ctx):
    return X * (1 + rng.uniform(-s, s, X.shape).astype(np.float32)), y, o


def p_gauss_nonneg(X, y, o, rng, s, ctx):
    return X * np.maximum(0, 1 + s * rng.standard_normal(X.shape, dtype=np.float32)), y, o


def p_doc_zero(X, y, o, rng, s, ctx):
    """Whole documents lose all features (set to 0) with prob s."""
    return np.where((rng.random(len(X)) < s)[:, None], np.float32(0), X), y, o


def p_clip_q(X, y, o, rng, s, ctx):
    """Winsorize every feature at its s-quantile over DEV (upper tail only)."""
    return np.minimum(X, np.quantile(X, s, axis=0).astype(np.float32)), y, o


def p_noise_singles(X, y, o, rng, s, ctx):
    """Multiplicative noise everywhere, then the 11 singles zeroed."""
    X2 = X * (1 + s * rng.standard_normal(X.shape, dtype=np.float32))
    X2[:, SINGLES_ALL] = 0
    return X2, y, o


FAMILIES = {
    'gauss_rel': (p_gauss_rel, [.05, .1, .2, .3, .5, .8], 3),
    'gauss_sd': (p_gauss_sd, [.05, .1, .2, .3, .5, .8], 3),
    'cell_zero': (p_cell_zero, [.05, .1, .2, .3, .5], 3),
    'cell_swap': (p_cell_swap, [.05, .1, .2, .3, .5], 3),
    'col_zero': (p_col_zero, [5, 10, 20, 40, 70], 5),
    'col_shuffle': (p_col_shuffle, [5, 10, 20, 40, 70], 5),
    'scale_global': (p_scale_global, [.1, .3, .5, 1., 2.], 3),
    'shift_global': (p_shift_global, [.1, .3, .5, 1.], 3),
    'scale_query': (p_scale_query, [.1, .3, .5, 1., 2.], 3),
    'quant': (p_quant, [1, 2], 1),
    'doc_sub': (p_doc_sub, [.3, .5, .7], 3),
    'bm25_top': (p_bm25_top, [20, 50], 1),
    'field_drop': (p_field_drop, FIELDS + ['singles'], 1),
    'group_drop': (p_group_drop, GROUPS, 1),
    'label_noise': (p_label_noise, [.1, .3], 3),
    # Follow-ups on the 11 query-independent features (126-136).
    'single_drop': (p_single_drop, list(SINGLE_SETS), 1),
    'singles_noise': (p_singles_noise, [.3, .5, .8, 1.2, 2.], 3),
    'text_noise': (p_text_noise, [.5, .8, 1.2], 3),
    'singles_shuffle': (p_singles_shuffle, ['all', 'clicks', 'noclicks'], 3),
    'singles_impute': (p_singles_impute, ['global_mean', 'query_mean'], 1),
    'gauss_rel2': (p_gauss_rel, [.6, .7, .9, 1., 1.2], 3),
    # Shapes that noise-augmented training may not cover (added after portal #401).
    'lognorm': (p_lognorm, [.3, .5, .8, 1.2], 3),
    'uniform_rel': (p_uniform_rel, [.5, 1., 1.5, 2.], 3),
    'gauss_nonneg': (p_gauss_nonneg, [.5, .8, 1.2], 3),
    'doc_zero': (p_doc_zero, [.1, .2, .3, .5], 3),
    'clip_q': (p_clip_q, [.5, .75, .9, .99], 1),
    'noise_singles': (p_noise_singles, [.3, .5, .8], 3),
}


def configs():
    yield 'clean', None, None, 1
    for family, (fn, strengths, versions) in FAMILIES.items():
        for s in strengths:
            yield f'{family}:{s}', fn, s, versions


# ----------------------------------------------------------------------------- matching

def match_stats(scores, c2):
    s, c = np.asarray(scores), np.asarray(c2)
    d = s - c
    rs, rc = np.argsort(np.argsort(s)), np.argsort(np.argsort(c))
    spearman = float(np.corrcoef(rs, rc)[0, 1])
    pearson = float(np.corrcoef(s, c)[0, 1]) if np.ptp(s) > 0 else 0.0
    slope = float(np.cov(s, c)[0, 1] / np.var(c, ddof=1))
    return {'offset': float(d.mean()), 'rmse_centered': float(np.sqrt(np.mean((d - d.mean()) ** 2))),
            'spearman': spearman, 'pearson': pearson, 'slope': slope}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs', 'robustness-bench'))
    ap.add_argument('--secondary', action='store_true', help='score the TRAIN+DEV models instead')
    ap.add_argument('--zoo', action='store_true', help='score the primary models plus the robust-training zoo')
    ap.add_argument('--zoo2', action='store_true', help='score the primary models plus the query-feature zoo')
    ap.add_argument('--only', nargs='*', help='config names to run (default: all)')
    ap.add_argument('--families', nargs='*', help='families to run, e.g. gauss_rel field_drop')
    ap.add_argument('--group-slice', default=None, help='a:b slice of the group_drop strengths')
    args = ap.parse_args()
    if args.group_slice:
        a, b = (int(v) for v in args.group_slice.split(':'))
        fn, strengths, versions = FAMILIES['group_drop']
        FAMILIES['group_drop'] = (fn, strengths[a:b], versions)
    os.makedirs(args.out, exist_ok=True)

    X, y, offsets = load_dev()
    ctx = {'sd': X.std(axis=0).astype(np.float32), 'gid': group_ids(offsets)}
    models = SECONDARY if args.secondary else PRIMARY
    if args.zoo:
        models = PRIMARY + [(label, os.path.join(ZOO_DIR, rel, 'model.txt'), None, None) for label, rel in ZOO]
    if args.zoo2:
        models = PRIMARY + [(label, os.path.join(ZOO_DIR, rel), None, None) for label, rel in ZOO2]
    rankers = [Ranker(*m) for m in models]
    c2 = [r.portal_c2 for r in rankers if r.portal_c2 is not None]
    tag = 'zoo2' if args.zoo2 else 'zoo' if args.zoo else 'secondary' if args.secondary else 'primary'
    path = os.path.join(args.out, f'{tag}.jsonl')
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)['config'] for line in f}

    for name, fn, strength, versions in configs():
        if (args.only and name not in args.only) or name in done:
            continue
        if args.families and name.split(':')[0] not in args.families:
            continue
        t0 = time.time()
        per_version = []
        for v in range(versions):
            if fn is None:
                Xp, yp, op = X, y, offsets
            else:
                rng = np.random.default_rng(1000 * v + 7)
                Xp, yp, op = fn(X, y, offsets, rng, strength, ctx)
            cache = {}
            per_version.append([float(ndcg10(r.predict(Xp, op, cache), yp, op).mean()) for r in rankers])
            del Xp, cache
        scores = np.mean(per_version, axis=0).tolist()
        row = {'config': name, 'versions': versions, 'scores': dict(zip([r.label for r in rankers], scores)),
               'per_version': per_version, **match_stats(scores[:len(c2)], c2), 'seconds': round(time.time() - t0, 1)}
        with open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(f"{name:32s} mean={np.mean(scores):.4f} rho={row['spearman']:+.2f} "
              f"rmse_c={row['rmse_centered']:.4f} slope={row['slope']:+.2f} off={row['offset']:+.4f} "
              f"[{' '.join(f'{x:.4f}' for x in scores)}] {row['seconds']}s", flush=True)


if __name__ == '__main__':
    main()
