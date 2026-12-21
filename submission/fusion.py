"""
submission/fusion.py -- rank fusion over the named base-ranker scores that
fuse_candidates() receives (assignment Sections 3.1 and 4.1).

Input convention for every function here: `base_scores` maps each candidate
doc_id to {channel_name: score}, HIGHER = BETTER for every channel (LMIR
scores are log-probabilities, i.e. negative -- larger is still better).
Output: {doc_id: fused_score}, higher = better. Ties in a channel are broken
by the dict's insertion order (the candidate order), so results are
deterministic.

Hand-written RRF, CombSUM, and CombMNZ (Section 4.1), with no fusion library.
Scores are expected to be finite. Channel selection defaults to the first
document's channels; an explicit empty selection contributes zero to every doc.
"""
from math import isfinite
from typing import Dict, Iterable, List, Optional


def _channels(base_scores: Dict[str, Dict[str, float]], channels: Optional[Iterable[str]]) -> List[str]:
    if channels is not None:
        return list(channels)
    first = next(iter(base_scores.values()), {})
    return list(first.keys())


def rrf_scores(base_scores: Dict[str, Dict[str, float]], channels: Optional[Iterable[str]] = None,
               c: float = 60.0) -> Dict[str, float]:
    """Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009):
    score(d) = sum over channels of 1 / (c + rank_channel(d)), ranks 1-based,
    best score = rank 1. Needs only each channel's ORDER, never its scale.
    c must be finite and nonnegative; c=0 is ordinary reciprocal rank.
    For n documents and m channels: O(m*n*log(n)) time, O(n+m) space.
    """
    if not isfinite(c) or c < 0:
        raise ValueError("c must be finite and nonnegative")
    scores = dict.fromkeys(base_scores, 0.0)
    for channel in _channels(base_scores, channels):
        # Start from candidate order for EVERY channel; stable sort resolves ties.
        ranked = sorted(base_scores, key=lambda d: base_scores[d][channel], reverse=True)
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] += 1.0 / (c + rank)
    return scores


def minmax_normalize(values: Dict[str, float]) -> Dict[str, float]:
    """Min-max normalise {doc: score} to [0, 1] within one channel. A channel
    where every document has the same score normalises to all zeros.
    Empty input returns an empty dict. Input scores must be finite.
    """
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi == lo:
        return {d: 0.0 for d in values}
    span = hi - lo
    if not isfinite(span):
        # Finite values near opposite float limits can overflow hi-lo. Rescale
        # first so the mathematically identical normalization remains finite.
        scale = max(abs(lo), abs(hi))
        lower, upper = lo / scale, hi / scale
        return {d: (v / scale - lower) / (upper - lower) for d, v in values.items()}
    return {d: (v - lo) / span for d, v in values.items()}


def combsum_scores(base_scores: Dict[str, Dict[str, float]],
                   channels: Optional[Iterable[str]] = None) -> Dict[str, float]:
    """CombSUM (Fox & Shaw, TREC-2 1994): sum of the per-channel MIN-MAX-
    normalised scores. O(m*n) time and O(n+m) space for m channels, n docs."""
    scores = dict.fromkeys(base_scores, 0.0)
    for channel in _channels(base_scores, channels):
        normalized = minmax_normalize({d: row[channel] for d, row in base_scores.items()})
        for doc_id, value in normalized.items():
            scores[doc_id] += value
    return scores


def combmnz_scores(base_scores: Dict[str, Dict[str, float]],
                   channels: Optional[Iterable[str]] = None) -> Dict[str, float]:
    """CombMNZ: CombSUM multiplied by the number of channels in which the
    document has a normalised score > 0. (Every candidate here has a score
    from every channel, so 'appears in the list' is defined as 'normalised
    score > 0' -- see docs/SUBMISSION_INTERFACE.md.)
    O(m*n) time and O(n+m) space for m channels, n docs.
    """
    scores = dict.fromkeys(base_scores, 0.0)
    counts = dict.fromkeys(base_scores, 0)
    for channel in _channels(base_scores, channels):
        normalized = minmax_normalize({d: row[channel] for d, row in base_scores.items()})
        for doc_id, value in normalized.items():
            scores[doc_id] += value
            if value > 0.0:
                counts[doc_id] += 1
    return {d: score * counts[d] for d, score in scores.items()}


def _normalized_weights(weights):
    if not weights or any(not isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError('channel weights must be finite, nonnegative, and nonempty')
    total = sum(weights.values())
    if total == 0:
        raise ValueError('at least one channel weight must be positive')
    if not isfinite(total):
        scale = max(weights.values())
        weights = {name:value/scale for name,value in weights.items()}
        total = sum(weights.values())
    return {name:value/total for name,value in weights.items()}


def weighted_fusion_scores(base_scores, weights, method='combsum', c=60.0):
    """Fixed nonnegative channel weights, fitted using TRAIN queries only.

    Weights are normalized to sum to one. Zero-weight channels are inactive.
    CombMNZ counts positive normalized values only in active channels. Public
    unweighted functions above retain their original definitions/signatures.
    """
    weights = _normalized_weights(weights)
    if method not in ['combsum','combmnz','rrf']:
        raise ValueError('unknown fusion method')
    if method == 'rrf' and (not isfinite(c) or c < 0):
        raise ValueError('c must be finite and nonnegative')
    scores = dict.fromkeys(base_scores, 0.0)
    counts = dict.fromkeys(base_scores, 0)
    for channel,weight in weights.items():
        if weight == 0:
            continue
        if method == 'rrf':
            order = sorted(base_scores,key=lambda d:base_scores[d][channel],reverse=True)
            for rank,doc in enumerate(order,1):
                scores[doc] += weight/(c+rank)
        else:
            values = minmax_normalize({d:row[channel] for d,row in base_scores.items()})
            for doc,value in values.items():
                scores[doc] += weight*value
                if value > 0:
                    counts[doc] += 1
    if method == 'combmnz':
        return {d:value*counts[d] for d,value in scores.items()}
    return scores
