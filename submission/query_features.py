"""Label-free features computed within one complete candidate query.

The model's explicit feature-name schema selects this transform. Ordinary
recipe/native LightGBM models retain their original raw-feature interface.
"""
import numpy as np


def query_feature_names(width, mode):
    if not isinstance(width, (int, np.integer)) or width <= 0:
        raise ValueError('feature width must be a positive integer')
    if mode == 'raw':
        return [f'Column_{i}' for i in range(width)]
    if mode == 'raw_rank_minmax_robust':
        return [f'qf3_{block}_{i}' for block in ('raw','rank','minmax','robust') for i in range(width)]
    if mode in ('rank_minmax', 'raw_rank_minmax'):
        relative = [f'qf2_rank_{i}' for i in range(width)]+[f'qf2_minmax_{i}' for i in range(width)]
        return [f'qf2_raw_{i}' for i in range(width)]+relative if mode == 'raw_rank_minmax' else relative
    if mode not in ('rank', 'raw_rank'):
        raise ValueError('unknown query feature mode')
    ranks = [f'qr1_rank_{i}' for i in range(width)]
    return [f'qr1_raw_{i}' for i in range(width)]+ranks if mode == 'raw_rank' else ranks


def infer_query_feature_mode(names):
    names = list(names)
    if any(n.startswith('qf3_') for n in names):
        if len(names) % 4 == 0 and names == query_feature_names(len(names)//4, 'raw_rank_minmax_robust'):
            return 'raw_rank_minmax_robust', len(names)//4
        raise ValueError('malformed reserved robust query-feature schema in model')
    if any(n.startswith('qf2_') for n in names):
        for mode, multiplier in [('rank_minmax', 2), ('raw_rank_minmax', 3)]:
            if len(names) % multiplier == 0 and names == query_feature_names(len(names)//multiplier, mode):
                return mode, len(names)//multiplier
        raise ValueError('malformed reserved query-feature schema in model')
    if not any(n.startswith('qr1_') for n in names):
        return 'raw', len(names)
    if names == query_feature_names(len(names), 'rank'):
        return 'rank', len(names)
    if len(names) % 2 == 0 and names == query_feature_names(len(names)//2, 'raw_rank'):
        return 'raw_rank', len(names)//2
    raise ValueError('malformed reserved query-feature schema in model')


def transform_grouped(features, groups, mode):
    """Batched training-time equivalent of transform_query_features.

    Returns exactly what applying transform_query_features to each consecutive query
    block (sizes in `groups`) would return, with one sort per column instead of a
    Python loop per query. Non-finite input or another mode falls back to that loop.
    """
    X = np.asarray(features, dtype=np.float32)
    groups = np.asarray(groups, dtype=np.int64)
    if X.ndim != 2 or groups.ndim != 1 or groups.sum() != len(X) or np.any(groups <= 0):
        raise ValueError('groups must partition the feature rows')
    if mode not in ('rank', 'raw_rank', 'rank_minmax', 'raw_rank_minmax') or not np.isfinite(X).all():
        bounds = np.r_[0, np.cumsum(groups)]
        return np.concatenate([transform_query_features(X[a:b], mode) for a, b in zip(bounds[:-1], bounds[1:])])
    n, width = X.shape
    gid = np.repeat(np.arange(len(groups)), groups)
    start = np.r_[0, np.cumsum(groups)[:-1]]
    ranks = np.empty((n, width), dtype=np.float32)
    ranges = np.empty((n, width), dtype=np.float32) if 'minmax' in mode else None
    for column in range(width):
        values = X[:, column]
        order = np.lexsort((values, gid))
        sv, sg = values[order], gid[order]
        new = np.r_[True, (sg[1:] != sg[:-1]) | (sv[1:] != sv[:-1])]
        bstart = np.flatnonzero(new)
        bstop = np.r_[bstart[1:], n]
        bgroup = sg[bstart]
        local = bstart - start[bgroup]
        count = groups[bgroup]
        constant = np.bincount(bgroup, minlength=len(groups))[bgroup] == 1
        with np.errstate(divide='ignore', invalid='ignore'):
            average = (local + (bstop - start[bgroup]) - 1) / (2 * (count - 1))
        average = np.where(constant, .5, average)
        ranks[order, column] = np.repeat(average, bstop - bstart)
        if ranges is not None:
            v64 = values.astype(np.float64)
            low, high = np.minimum.reduceat(v64, start), np.maximum.reduceat(v64, start)
            span = (high - low)[gid]
            with np.errstate(divide='ignore', invalid='ignore'):
                ranges[:, column] = np.where(span == 0, .5, (v64 - low[gid]) / span)
    if mode == 'rank':
        return ranks
    if mode == 'raw_rank':
        return np.concatenate((X, ranks), axis=1)
    if mode == 'rank_minmax':
        return np.concatenate((ranks, ranges), axis=1)
    return np.concatenate((X, ranks, ranges), axis=1)


def transform_query_features(features, mode):
    """Average-tie ranks in [0,1]; constant/singleton columns map to 0.5.

    Missing values remain missing and do not enter observed-value ranks. Float32
    conversion matches offline training. No statistic is shared between queries.
    """
    X = np.asarray(features, dtype=np.float32)
    if X.ndim != 2 or mode not in ('raw', 'rank', 'raw_rank', 'rank_minmax', 'raw_rank_minmax', 'raw_rank_minmax_robust'):
        raise ValueError('features must be a matrix and mode must be known')
    if mode == 'raw_rank_minmax_robust':
        # Preserve all existing blocks exactly; the new block uses only this
        # query's finite observations. Quantize before statistics, as fitting
        # and inference both consume the same float32 candidate features.
        base = transform_query_features(X, 'raw_rank_minmax')
        distances = np.full(X.shape, np.nan, dtype=np.float32)
        if len(X):
            finite = np.isfinite(X)
            columns = finite.any(axis=0)
            if columns.any():
                values = X[:, columns].astype(np.float64)
                observed = finite[:, columns]
                if observed.all():
                    lower, middle, upper = np.quantile(values, [.25,.5,.75], axis=0)
                    spread = np.ptp(values, axis=0)
                else:
                    values = np.where(observed, values, np.nan)
                    lower, middle, upper = np.nanquantile(values, [.25,.5,.75], axis=0)
                    spread = np.nanmax(values, axis=0)-np.nanmin(values, axis=0)
                scale = np.where(upper>lower, upper-lower, np.where(spread>0, spread, 1.))
                distances[:, columns] = np.clip((values-middle)/scale, -5., 5.)
        return np.concatenate((base, distances), axis=1)
    if mode == 'raw':
        return X.copy()
    if mode in ('rank_minmax', 'raw_rank_minmax'):
        # Double-precision arithmetic avoids overflow for opposite float32
        # extremes. Nonfinite observations carry no range information.
        ranges = np.full(X.shape, np.nan, dtype=np.float32)
        for column in range(X.shape[1]):
            valid = np.isfinite(X[:, column])
            if not valid.any():
                continue
            values = X[valid, column].astype(np.float64)
            low, high = values.min(), values.max()
            ranges[valid, column] = .5 if high == low else (values-low)/(high-low)
        ranks = transform_query_features(X, 'rank')
        parts = (X, ranks, ranges) if mode == 'raw_rank_minmax' else (ranks, ranges)
        return np.concatenate(parts, axis=1)
    ranks = np.full(X.shape, np.nan, dtype=np.float32)
    order = np.argsort(X, axis=0, kind='stable')
    for column in range(X.shape[1]):
        indices = order[:, column]
        values = X[indices, column]
        count = int(np.count_nonzero(~np.isnan(values)))
        if not count:
            continue
        if count == 1 or values[0] == values[count-1]:
            ranks[indices[:count], column] = .5
            continue
        starts = np.flatnonzero(np.r_[True, values[1:count] != values[:count-1]])
        stops = np.r_[starts[1:], count]
        average = (starts+stops-1)/(2*(count-1))
        ranks[indices[:count], column] = np.repeat(average, stops-starts)
    return np.concatenate((X, ranks), axis=1) if mode == 'raw_rank' else ranks
