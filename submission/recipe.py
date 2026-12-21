"""
submission/recipe.py -- your training recipe (assignment Section 4.1, Track C1).

Staff call train() ONCE per hidden benchmark (two undisclosed flat-feature LTR datasets) on that
benchmark's train and vali files, in an isolated directory, then evaluate the model it writes on the benchmark's
held-out split through YOUR prepare() / rerank_with_ltr(). Contract:

  * signature: train(train_path, vali_path, out_model_path, seed=0) -> None
  * the files are flat-feature SVMLight (label qid:N 1:v ... D:v), D unknown (at most ~300), labels integers
    0..4 (possibly fewer levels), at most ~500k training rows; feature meanings are NOT given
  * write a LightGBM text model (or whatever your prepare() loads) to out_model_path
  * 20 minutes wall-clock PER BENCHMARK on 4 CPU threads; no network; read only the two input files; deterministic given seed
  * a recipe that raises, times out, or writes a model prepare() cannot load scores 0 on that benchmark

Part 10 uses one regularized, size-adaptive LambdaMART fit. TRAIN determines
leaf support and binning; the supplied validation queries choose the best
iteration using the staff's graded, query-macro nDCG@10 convention. Validation
rows never enter the gradient fit. Work caps depend on input shape, not elapsed
time, preserving repeatability. No feature identities or external files are used.

Each column is also given two label-free within-query views, its rank and min-max
position among that query's candidates (submission/query_features.py). The saved
model's feature names record this, so prepare()/rerank_with_ltr() rebuild the same
views at inference. A shape-only rule drops to raw+rank or raw for very wide data.

Test it locally on the synthetic transfer sets:  python scripts/run_recipe.py
"""
import warnings

import numpy as np

from submission.query_features import query_feature_names, transform_grouped


def _group_sizes(qids):
    sizes, last = [], object()
    for q in qids:
        if q == last:
            sizes[-1] += 1
        else:
            sizes.append(1)
            last = q
    return sizes


def _training_rows(path):
    """Parse one row at a time; never retain a corpus of Python feature tuples."""
    with open(path, 'rb') as stream, warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        index_limit = np.iinfo(np.intp).max
        feature_limit = np.finfo(np.float32).max
        for line_number, raw in enumerate(stream, 1):
            line = raw.split(b'#', 1)[0].strip()
            if not line:
                continue
            try:
                header = line.split(None, 2)
                label = int(header[0])
                if not 0 <= label <= 4 or len(header) < 2 or not header[1].startswith(b'qid:') or not header[1][4:]:
                    raise ValueError('expected integer relevance 0..4 and nonempty qid')
                payload = header[2] if len(header) == 3 else b''
                values = np.fromstring(payload.replace(b':', b' '), dtype=np.float64, sep=' ')
                if len(values) % 2 or payload.count(b':') != len(values)//2 or not np.isfinite(values).all():
                    raise ValueError('expected finite index:value pairs')
                indices, features = values[::2], values[1::2]
                if (np.any(indices < 1) or np.any(indices >= index_limit)
                        or np.any(indices != np.floor(indices)) or np.any(np.abs(features) > feature_limit)):
                    raise ValueError('invalid feature index or float32 value')
                indices = indices.astype(np.intp) - 1
                if len(np.unique(indices)) != len(indices):
                    raise ValueError('duplicate feature index')
                yield header[1][4:], label, indices, features
            except (ValueError, IndexError, DeprecationWarning) as error:
                raise ValueError(f'invalid training row {line_number}: {error}') from error


def _read_training_data(path, min_width=0):
    """Parse text once into dense chunks, then assemble in staff query order.

    Roughly two float32 matrix payloads at assembly, rather than one Python
    object per feature. Late and unsorted sparse columns and interleaved queries
    work without a second text parse. Chunk widths grow only when needed.
    """
    chunk_rows = 8192
    chunks, codes_by_query, counts = [], {}, []
    width, rows, used = min_width, 0, 0
    features = labels = codes = None
    for qid, label, indices, values in _training_rows(path):
        if len(indices):
            width = max(width, int(indices.max()) + 1)
        if features is None or used == chunk_rows:
            if features is not None:
                chunks.append((features, labels, codes, used))
            features = np.zeros((chunk_rows, max(width, 1)), dtype=np.float32)
            labels = np.empty(chunk_rows, dtype=np.int32)
            codes = np.empty(chunk_rows, dtype=np.int32)
            used = 0
        elif width > features.shape[1]:
            grown = np.zeros((chunk_rows, max(width, 2*features.shape[1])), dtype=np.float32)
            grown[:used, :features.shape[1]] = features[:used]
            features = grown
            del grown
        if qid not in codes_by_query:
            codes_by_query[qid] = len(counts)
            counts.append(0)
        code = codes_by_query[qid]
        features[used, indices] = values
        labels[used], codes[used] = label, code
        counts[code] += 1
        used += 1
        rows += 1
    if not rows or not width:
        raise ValueError('training input needs rows and at least one feature')
    chunks.append((features, labels, codes, used))
    del features, labels, codes
    query_codes = np.concatenate([chunk[2][:chunk[3]] for chunk in chunks])
    # Inverse stable permutation maps source rows to query-grouped output rows.
    order = np.argsort(query_codes, kind='stable')
    positions = np.empty(rows, dtype=np.intp)
    positions[order] = np.arange(rows)
    X = np.zeros((rows, width), dtype=np.float32)
    y = np.empty(rows, dtype=np.int32)
    offset = 0
    for index in range(len(chunks)):
        features, labels, _, used = chunks[index]
        columns = min(features.shape[1], width)
        destinations = positions[offset:offset+used]
        X[destinations, :columns] = features[:used, :columns]
        y[destinations] = labels[:used]
        offset += used
        chunks[index] = None
    return X, y, np.asarray(counts, dtype=np.int32)


# Frozen after the bounded TRAIN-only Part 10 comparison. The two profiles
# differ in capacity, not feature identities; no config file is read at runtime.
_PROFILE = 'expressive'


def _make_ndcg_evaluator(labels, groups):
    """Cache ideal gains; zero-relevance queries contribute zero, ties are stable."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if (labels.ndim != 1 or groups.ndim != 1 or not len(groups)
            or np.any(groups <= 0) or np.any(groups != np.floor(groups))
            or int(groups.sum()) != len(labels)):
        raise ValueError('groups must partition every validation row')
    gains = np.exp2(labels.astype(np.float64)) - 1
    discount = 1 / np.log2(np.arange(2, 12, dtype=np.float64))
    queries, start = [], 0
    for size in groups:
        stop = start + int(size)
        local = gains[start:stop]
        weights = discount[:min(10, len(local))]
        ideal = float(np.dot(np.sort(local)[::-1][:10], weights))
        if ideal > 0:
            queries.append((start, stop, local, weights / ideal))
        start = stop

    def evaluate(predictions, _dataset):
        total = 0.0
        for start, stop, local, weights in queries:
            order = np.argsort(-predictions[start:stop], kind='stable')[:10]
            total += float(np.dot(local[order], weights))
        return 'staff_ndcg@10', total / len(groups), True
    return evaluate


def _recipe_parameters(rows, features, seed, profile):
    if profile not in {'balanced', 'expressive'}:
        raise ValueError('unknown transfer recipe profile')
    support = max(10, min(100, rows // 4000))
    leaves = 31 if profile == 'balanced' else 63
    # Small corpora cannot support a large tree, regardless of label scale.
    leaves = max(2, min(leaves, rows // (2 * support)))
    params = {
        'objective': 'lambdarank', 'metric': 'None', 'learning_rate': .05,
        'num_leaves': leaves, 'min_data_in_leaf': support, 'lambda_l2': 5.,
        'feature_fraction': .9, 'bagging_fraction': .8, 'bagging_freq': 1,
        'lambdarank_truncation_level': 30, 'max_bin': 127,
        'num_threads': 4, 'deterministic': True, 'force_col_wise': True,
        'seed': seed, 'data_random_seed': seed, 'feature_fraction_seed': seed,
        'bagging_seed': seed, 'verbose': -1,
    }
    rounds = 800 if rows * features >= 100_000_000 else 1200
    return params, rounds


# Label-free within-query views (rank and min-max of every column inside its own query,
# submission/query_features.py) added to the raw columns. On MSLR TRAIN->DEV they raise
# nDCG@10 by .0095 (6,000 queries) and .017 (1,500 queries); scripts/c1_experiment.py.
# Width grows 3x (or 2x), so a shape-only rule keeps the fit inside the 20-minute cap.
# Measured end to end (parse + fit, 4 threads): 500k rows x 200 raw -> raw+rank in 130 s.
_MAX_EXPANDED_CELLS = {'raw_rank_minmax': 300_000_000, 'raw_rank': 400_000_000}


def _feature_mode(rows, width):
    if rows * width * 3 <= _MAX_EXPANDED_CELLS['raw_rank_minmax']:
        return 'raw_rank_minmax'
    if rows * width * 2 <= _MAX_EXPANDED_CELLS['raw_rank']:
        return 'raw_rank'
    return 'raw'


def _fit_recipe(training, validation, seed=0, profile=None, mode=None):
    """One TRAIN fit; the supplied validation data select only its prefix."""
    import lightgbm as lgb
    X, y, groups = training
    V, vy, vg = validation
    width = max(X.shape[1], V.shape[1])
    if X.shape[1] < width:
        X = np.pad(X, ((0, 0), (0, width - X.shape[1])))
    if V.shape[1] < width:
        V = np.pad(V, ((0, 0), (0, width - V.shape[1])))
    mode = mode or _feature_mode(len(y), width)
    names = 'auto'
    if mode != 'raw':
        X, V = transform_grouped(X, groups, mode), transform_grouped(V, vg, mode)
        names = query_feature_names(width, mode)
    params, rounds = _recipe_parameters(len(y), X.shape[1], seed, profile or _PROFILE)
    train_set = lgb.Dataset(X, label=y, group=groups, feature_name=names)
    valid_set = lgb.Dataset(V, label=vy, group=vg, reference=train_set)
    informative = any(np.ptp(vy[a:b]) > 0 for a, b in zip(
        np.r_[0, np.cumsum(vg)[:-1]], np.cumsum(vg)))
    if not informative:
        # No validation ordering can distinguish prefixes. A fixed duration
        # avoids selecting iteration one on a constant validation metric.
        return lgb.train(params, train_set, num_boost_round=min(rounds, 200))
    return lgb.train(params, train_set, num_boost_round=rounds,
                     valid_sets=[valid_set], valid_names=['validation'],
                     feval=_make_ndcg_evaluator(vy, vg),
                     callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)])


def train(train_path: str, vali_path: str, out_model_path: str, seed: int = 0) -> None:
    training = _read_training_data(train_path)
    validation = _read_training_data(vali_path, min_width=training[0].shape[1])
    booster = _fit_recipe(training, validation, seed=seed)
    booster.save_model(out_model_path, num_iteration=booster.best_iteration or -1)
