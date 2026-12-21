"""Bounded-memory data and exact-metric helpers for offline baseline experiments."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np

from harness.feature_names import BASE_RANKER_CHANNELS
from harness.metrics import average_precision, ndcg_at_k
from submission.fusion import combmnz_scores, combsum_scores, rrf_scores


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def query_blocks(qids):
    """Yield contiguous (opaque query ID, start, stop) blocks in source order."""
    qids = np.asarray(qids)
    if qids.ndim != 1:
        raise ValueError('qids must be one-dimensional')
    if not len(qids):
        return
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    names = qids[starts]
    if len(set(names.tolist())) != len(names):
        raise ValueError('queries must be contiguous')
    for name, start, stop in zip(names, starts, np.r_[starts[1:], len(qids)]):
        yield str(name), int(start), int(stop)


def cache_split(path, cache_dir, *, n_features, expected_rows, expected_sha256):
    """Stream checked LETOR rows to read-only .npy maps; reuse only checked bytes.

    The caller supplies the known shape and source SHA-256 from data validation.
    This avoids the staff reader's full-corpus lists of Python feature tuples.
    All temporary feature storage is disk-backed. A complete manifest is written
    last; unknown existing directories and corrupted caches are never overwritten.
    """
    path, cache_dir = Path(path), Path(cache_dir)
    if expected_rows <= 0 or n_features <= 0:
        raise ValueError('cache shape must be positive')
    manifest_path = cache_dir / 'manifest.json'
    files = ['X.npy', 'y.npy', 'qids.npy']
    if cache_dir.exists():
        if not manifest_path.is_file():
            raise FileExistsError(f'incomplete or unknown cache directory: {cache_dir}')
        if file_sha256(path) != expected_sha256:
            raise ValueError('source checksum changed')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (manifest['source_sha256'], manifest['rows'], manifest['n_features']) != (expected_sha256, expected_rows, n_features):
            raise ValueError('cache metadata does not match requested data')
        for name in files:
            if file_sha256(cache_dir / name) != manifest['cache_sha256'][name]:
                raise ValueError(f'cache checksum mismatch: {name}')
    else:
        cache_dir.mkdir(parents=True)
        features, complete = None, False
        try:
            features = np.lib.format.open_memmap(cache_dir/'X.npy', mode='w+', dtype=np.float32,
                                                shape=(expected_rows, n_features))
            labels = np.empty(expected_rows, dtype=np.int64)
            names, starts, seen = [], [], set()
            rows, last = 0, None
            dense_indices = np.arange(1, n_features + 1)
            digest = hashlib.sha256()
            with warnings.catch_warnings(), path.open('rb') as stream:
                warnings.simplefilter('error', DeprecationWarning)
                for line_number, raw in enumerate(stream, 1):
                    digest.update(raw)
                    body = raw.split(b'#', 1)[0].strip()
                    if not body:
                        continue
                    try:
                        if rows >= expected_rows:
                            raise ValueError('too many rows')
                        parts = body.split(maxsplit=2)
                        grade = float(parts[0])
                        if not np.isfinite(grade) or not grade.is_integer() or not 0 <= grade <= 4:
                            raise ValueError('relevance must be an integer from 0 to 4')
                        if len(parts) < 2 or not parts[1].startswith(b'qid:') or len(parts[1]) <= 4:
                            raise ValueError('missing query ID')
                        qid = parts[1][4:].decode('ascii')
                        if qid != last:
                            if qid in seen:
                                raise ValueError('noncontiguous query')
                            seen.add(qid); names.append(qid); starts.append(rows)
                            last = qid
                        values = np.fromstring(parts[2].replace(b':', b' '), sep=' ', dtype=np.float64) if len(parts) == 3 else np.empty(0)
                        if len(values) % 2 or (len(parts) == 3 and len(values) != 2 * parts[2].count(b':')):
                            raise ValueError('malformed feature tokens')
                        indices = values[::2]
                        if not np.isfinite(values).all() or (len(indices) and (
                            indices[0] < 1 or indices[-1] > n_features or
                            not np.all(np.diff(indices) > 0) or not np.all(indices == np.floor(indices))
                        )):
                            raise ValueError('invalid feature index or value')
                        with np.errstate(over='raise', invalid='raise'):
                            row_values = values[1::2].astype(np.float32)
                        if np.array_equal(indices, dense_indices):
                            features[rows] = row_values
                        else:
                            features[rows] = 0
                            features[rows, indices.astype(np.int64) - 1] = row_values
                        labels[rows] = int(grade)
                        rows += 1
                    except (ValueError, IndexError, UnicodeDecodeError, FloatingPointError, DeprecationWarning) as exc:
                        raise ValueError(f'{path}:{line_number}: {exc}') from exc
                    if rows % 100000 == 0:
                        print(f'{path.name}: cached {rows:,} rows', flush=True)
            if rows != expected_rows:
                raise ValueError(f'expected {expected_rows} rows, found {rows}')
            if digest.hexdigest() != expected_sha256:
                raise ValueError('source checksum mismatch')
            features.flush()
            features._mmap.close()
            features = None
            np.save(cache_dir/'y.npy', labels, allow_pickle=False)
            qids = np.repeat(np.asarray(names), np.diff(starts + [rows]))
            np.save(cache_dir/'qids.npy', qids, allow_pickle=False)
            manifest = {'format_version': 1, 'source_sha256': expected_sha256, 'rows': rows,
                        'n_features': n_features, 'query_ids': names, 'query_offsets': starts + [rows],
                        'cache_sha256': {name: file_sha256(cache_dir/name) for name in files}}
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            complete = True
        finally:
            if features is not None:
                features._mmap.close()
            if not complete:
                # Only remove the explicit files owned by this creation attempt.
                for name in files + ['manifest.json']:
                    (cache_dir/name).unlink(missing_ok=True)
                cache_dir.rmdir()
    result = tuple(np.load(cache_dir/name, mmap_mode='r', allow_pickle=False) for name in files)
    if result[0].shape != (expected_rows, n_features) or any(a.shape != (expected_rows,) for a in result[1:]):
        raise ValueError('cache array shape mismatch')
    return result

def evaluate_scores(scores, labels, qids):
    """Use the unchanged staff nDCG/AP definitions, macro averaged over queries."""
    scores, labels, qids = np.asarray(scores), np.asarray(labels), np.asarray(qids)
    if scores.ndim != 1 or labels.ndim != 1 or qids.ndim != 1 or not (len(scores) == len(labels) == len(qids)):
        raise ValueError('scores, labels, and qids must be parallel one-dimensional arrays')
    if not np.isfinite(scores).all() or not np.isfinite(labels).all():
        raise ValueError('scores and labels must be finite')
    per_query = {}
    for qid, start, stop in query_blocks(qids):
        local_labels = labels[start:stop]
        qrels = {str(i): int(label) for i, label in enumerate(local_labels)}
        order = np.argsort(-scores[start:stop], kind='stable')[:10]
        ranked = [str(i) for i in order]
        per_query[qid] = {'ndcg@10': ndcg_at_k(ranked, qrels),
                          'map@10': average_precision(ranked, qrels),
                          'num_candidates': stop - start}
    aggregate = {metric: sum(per_query[q][metric] for q in sorted(per_query)) / len(per_query) if per_query else 0.0
                 for metric in ['ndcg@10', 'map@10']}
    return {'aggregate': aggregate, 'per_query': per_query, 'num_queries_scored': len(per_query)}

def fused_predictions(X, qids, method):
    functions = {'rrf': rrf_scores, 'combsum': combsum_scores, 'combmnz': combmnz_scores}
    function = functions[method]
    if len(X) != len(qids) or X.shape[1] < max(BASE_RANKER_CHANNELS.values()):
        raise ValueError('fusion requires parallel MSLR rows and query IDs')
    scores = np.empty(len(X), dtype=np.float64)
    for _, start, stop in query_blocks(qids):
        base = {str(i): {name: float(X[start+i, index-1]) for name,index in BASE_RANKER_CHANNELS.items()}
                for i in range(stop-start)}
        fused = function(base)
        scores[start:stop] = [fused[str(i)] for i in range(stop-start)]
    return scores

def batched_predict(scorer, X, batch_size=4096):
    """Bound the staff scorer's preprocessing/forward memory while keeping order."""
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    scores = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), batch_size):
        stop = min(start + batch_size, len(X))
        batch = np.asarray(scorer(X[start:stop]))
        if batch.shape != (stop-start,) or not np.isfinite(batch).all():
            raise ValueError('model returned invalid scores')
        scores[start:stop] = batch
    return scores
