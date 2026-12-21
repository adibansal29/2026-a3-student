"""
submission/pointwise_pairwise.py -- the pointwise / pairwise models (assignment Sections 4.1, 4.3 and 7).
Read docs/RANKNET_PRIMER.md first; no prior neural-network experience is assumed.

Both models use the SAME scoring network (harness/neural.py: ScoringNetwork), so the only difference between
them is the loss you write:
  pointwise: squared error between the network's score and the graded label
  pairwise : RankNet -- for a pair (i more relevant than j), loss =
             log(1 + exp(-(s_i - s_j))), i.e. -log sigmoid(s_i - s_j)

PROVIDED : ScoringNetwork, make_scorer, save_scorer, load_scorer (harness/neural.py), dev_ndcg, and the
           overall shape of train_model().
IMPLEMENTED: seeded CPU training, textbook losses, uniform capped preference-pair
sampling without quadratic pair arrays, minibatching, per-epoch nDCG@10, early
stopping, and best-checkpoint restoration. Validation is standardized once and
scored in document batches before complete query rankings are evaluated.
ALLOWED  : PyTorch tensors, autograd, nn layers, activations, optimizers
           (Adam/SGD), random-seed utilities.
NOT ALLOWED: any ready-made ranking loss or LTR trainer (allRank, TF-Ranking,
           PT-Ranking, RankLib, ...) and LightGBM/XGBoost for these two
           models. torch's MarginRankingLoss is a HINGE loss, not RankNet.

TWO JOBS, KEEP THEM SEPARATE.
  1. Correctness (hand-checked): the functions below are tested by NAME and SIGNATURE (docs/GRADING.md) against
     their textbook definitions. Keep them exactly as declared -- in particular ranknet_loss must stay the plain,
     unweighted RankNet loss.
  2. Track P (leaderboard): your submitted pairwise_model.pt is scored on held-out data. To make it rank better you
     MAY change, in your own extra functions / train_model options: how pairs are sampled (e.g. favour large
     label gaps or top-ranked documents), pairs per query, epochs, learning rate, batch size, the MLP's width and
     depth (at most MAX_HIDDEN_LAYERS hidden layers of at most MAX_WIDTH units: pass e.g. hidden=[128, 64]), and
     per-pair weights such as |delta nDCG| (which turns RankNet into LambdaRank) -- write such weighting as a
     separate function (e.g. weighted_ranknet_loss), never inside ranknet_loss.
     You may NOT: train on anything but relevance labels (no distillation from LambdaMART or any other model's
     scores), or change the artifact format: staff load it with their own copy of harness/neural.py, and an
     artifact that breaks the bounds scores 0 on Track P. Declare the splits you trained and tuned on.

Artifacts to ship in submission/: pointwise_model.pt and pairwise_model.pt (see scripts/train_neural.py).
"""
import copy
from math import isfinite
import random
from typing import Callable, Dict, List

import numpy as np
import torch
from torch import nn

from harness.metrics import mean_ndcg_from_scores
from harness.preprocessing import Standardizer
# PROVIDED, and also what staff use to load your artifacts (assignment Section 7, Track P):
from harness.neural import MAX_HIDDEN_LAYERS, MAX_WIDTH, ScoringNetwork, load_scorer, make_scorer, save_scorer  # noqa: F401


def set_seed(seed: int) -> None:
    """Make training reproducible -- seed Python's `random`, NumPy,
    and torch (torch.manual_seed). Staff check two runs with the same seed
    give identical weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _check_loss_inputs(left: torch.Tensor, right: torch.Tensor) -> None:
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape or left.numel() == 0:
        raise ValueError("loss inputs must be nonempty 1-D tensors of equal length")


def pointwise_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean squared error between predicted scores and graded labels
    (both 1-D tensors of equal length). Returns a scalar tensor.
    Example: scores=[1, 2], labels=[0, 2] -> ((1-0)^2 + (2-2)^2) / 2 = 0.5"""
    _check_loss_inputs(scores, labels)
    return ((scores - labels) ** 2).mean()


def _sample_pair_offsets(total: int, count: int, rng: np.random.RandomState) -> np.ndarray:
    """Uniform subset of virtual pair offsets; Floyd sampling uses O(count) space.

    Unlike RandomState.choice(total, replace=False), this never allocates a
    permutation of the entire, potentially quadratic, pair population.
    """
    if count == total:
        return np.arange(total, dtype=np.int64)
    limits = np.arange(total - count + 1, total + 1, dtype=np.int64)
    draws = rng.randint(0, limits, dtype=np.int64)
    selected = set()
    offsets = np.empty(count, dtype=np.int64)
    for i, draw in enumerate(draws.tolist()):
        chosen = total - count + i if draw in selected else draw
        selected.add(chosen)
        offsets[i] = chosen
    return offsets


def make_pairs(qids, labels, pairs_per_query: int, rng: np.random.RandomState) -> np.ndarray:
    """Build within-query preference pairs.

    qids  : one query id per ROW (any hashable; rows of a query may be anywhere)
    labels: one graded relevance label per row
    Return an int array of shape (P, 2) of ROW INDICES: column 0 is the
    strictly MORE relevant document of the pair, column 1 the less relevant one.
    Rules (all checked by staff): (a) both rows from the SAME query; (b) only
    pairs with different labels (ties carry no preference); (c) oriented
    more-relevant first; (d) at most `pairs_per_query` pairs per query -- sample
    without replacement using `rng` (a NumPy RandomState) so runs are
    reproducible. Never build the pairs of the whole TRAIN split at once.
    Example: qids=[a,a,a,b,b], labels=[2,0,1,1,1], pairs_per_query large ->
    the 3 pairs (0,1), (0,2), (2,1); query b has only ties -> no pairs."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(qids) != len(labels) or not np.isfinite(labels).all():
        raise ValueError("qids and finite 1-D labels must have equal length")
    if not isinstance(pairs_per_query, (int, np.integer)) or pairs_per_query < 0:
        raise ValueError("pairs_per_query must be a nonnegative integer")
    if not len(labels) or pairs_per_query == 0:
        return np.empty((0, 2), dtype=np.int64)

    by_query: Dict[object, List[int]] = {}
    for row, qid in enumerate(qids):
        by_query.setdefault(qid, []).append(row)
    chunks = []
    for rows in by_query.values():
        rows = np.asarray(rows, dtype=np.int64)
        ordered = rows[np.argsort(labels[rows], kind="stable")]
        grades = labels[ordered]
        starts = np.flatnonzero(np.r_[True, grades[1:] != grades[:-1]])
        if len(starts) < 2:
            continue
        counts = np.diff(np.r_[starts, len(rows)])
        # A grade block pairs each of its documents with all strictly lower
        # grades in the sorted prefix. Each valid ordered pair has one offset.
        lower_counts = starts[1:]
        ends = np.cumsum(counts[1:] * lower_counts, dtype=np.int64)
        total = int(ends[-1])
        offsets = _sample_pair_offsets(total, min(pairs_per_query, total), rng)
        blocks = np.searchsorted(ends, offsets, side="right")
        within = offsets - np.r_[0, ends[:-1]][blocks]
        lower = lower_counts[blocks]
        preferred = ordered[lower + within // lower]
        other = ordered[within % lower]
        chunks.append(np.column_stack((preferred, other)))
    return np.concatenate(chunks) if chunks else np.empty((0, 2), dtype=np.int64)


def ranknet_loss(s_preferred: torch.Tensor, s_other: torch.Tensor) -> torch.Tensor:
    """RankNet loss. For each pair, log(1 + exp(-(s_i - s_j))), where
    s_preferred = s_i is the score of the more relevant document. Average over
    the pairs (scalar tensor). Use a numerically stable form -- softplus(-d) or
    torch.logaddexp(0, -d) with d = s_i - s_j -- not a raw exp.
    Example: s_preferred=[2, 0], s_other=[0, 0] ->
    mean(log(1+e^-2), log 2) = mean(0.126928, 0.693147) = 0.410038"""
    _check_loss_inputs(s_preferred, s_other)
    return torch.nn.functional.softplus(s_other - s_preferred).mean()


def pointwise_step(network: nn.Module, optimizer, x: torch.Tensor, y: torch.Tensor) -> float:
    """One optimisation step on a minibatch of documents: zero the
    gradients, forward pass, pointwise_loss, loss.backward(), optimizer.step().
    Return the loss as a float. (Forgetting optimizer.zero_grad() is the classic
    bug: gradients silently accumulate across batches.)"""
    optimizer.zero_grad(set_to_none=True)
    loss = pointwise_loss(network(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


def pairwise_step(network: nn.Module, optimizer, x_preferred: torch.Tensor, x_other: torch.Tensor) -> float:
    """One optimisation step on a minibatch of pairs. x_preferred /
    x_other are (batch, n_features) feature tensors of each pair's more / less
    relevant document. Run both through the SAME network (shared weights),
    ranknet_loss on the two score vectors, backward, step. Return the loss as a
    float. Staff check one step on a pair raises s_preferred - s_other."""
    optimizer.zero_grad(set_to_none=True)
    loss = ranknet_loss(network(x_preferred), network(x_other))
    loss.backward()
    optimizer.step()
    return loss.item()


def weighted_ranknet_loss(s_preferred, s_other, weights):
    """Separate optional objective: mean softplus weighted by detached |delta nDCG|."""
    _check_loss_inputs(s_preferred, s_other)
    if (weights.ndim != 1 or weights.shape != s_preferred.shape
            or not torch.isfinite(weights).all() or torch.any(weights < 0)):
        raise ValueError('weights must be finite, nonnegative and match the score vector')
    weights = weights.detach().to(device=s_preferred.device, dtype=s_preferred.dtype)
    total = weights.sum()
    losses = torch.nn.functional.softplus(s_other - s_preferred)
    return (losses * weights).sum() / total if total.item() > 0 else (losses * weights).sum()


def weighted_pairwise_step(network, optimizer, x_preferred, x_other, weights):
    optimizer.zero_grad(set_to_none=True)
    loss = weighted_ranknet_loss(network(x_preferred), network(x_other), weights)
    if torch.any(weights > 0):
        loss.backward()
        optimizer.step()
    return loss.item()


def ndcg_pair_weights(scores, labels, qids, pairs, k=10):
    """Absolute nDCG@k change from swapping a sampled pair at current ranks.

    Stable row-order ties; O(rows + sampled pairs) memory, no all-pairs matrix.
    Training refreshes ranks once per epoch; these weights carry no gradients.
    """
    scores, labels, pairs = np.asarray(scores), np.asarray(labels), np.asarray(pairs)
    if (scores.ndim != 1 or labels.shape != scores.shape or len(qids) != len(scores)
            or not np.isfinite(scores).all() or not np.isfinite(labels).all()
            or np.any(labels < 0) or np.any(labels > 4)
            or not isinstance(k, (int, np.integer)) or k <= 0):
        raise ValueError('invalid scores, labels, qids or cutoff')
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError('pairs must be an integer (P, 2) array')
    if np.any(pairs < 0) or np.any(pairs >= len(scores)):
        raise ValueError('pair index outside rows')
    by_query = {}
    for row, qid in enumerate(qids):
        by_query.setdefault(qid, []).append(row)
    discounts = np.zeros(len(scores), dtype=np.float64)
    ideals = np.zeros(len(scores), dtype=np.float64)
    query_codes = np.empty(len(scores), dtype=np.int64)
    gains = np.exp2(labels.astype(np.float64)) - 1
    for code, rows in enumerate(by_query.values()):
        rows = np.asarray(rows)
        query_codes[rows] = code
        top = min(k, len(rows))
        discount = 1 / np.log2(np.arange(2, top + 2))
        ranked = rows[np.argsort(-scores[rows], kind='stable')]
        discounts[ranked[:top]] = discount
        ideals[rows] = np.dot(np.sort(gains[rows])[::-1][:top], discount)
    preferred, other = pairs[:, 0], pairs[:, 1]
    if np.any(query_codes[preferred] != query_codes[other]) or np.any(labels[preferred] <= labels[other]):
        raise ValueError('pairs must be strictly preferred documents within the same query')
    result = np.abs((gains[preferred]-gains[other]) * (discounts[preferred]-discounts[other]))
    np.divide(result, ideals[preferred], out=result, where=ideals[preferred] > 0)
    result[ideals[preferred] == 0] = 0
    return result.astype(np.float32)


def label_gap_pair_weights(labels, pairs):
    """Positive relevance-grade gaps for already sampled preference pairs.

    This optional weighting uses labels only and allocates one value per sampled
    pair. The graded make_pairs and plain ranknet_loss remain unchanged.
    """
    labels, pairs = np.asarray(labels), np.asarray(pairs)
    if (labels.ndim != 1 or not np.isfinite(labels).all()
            or np.any(labels < 0) or np.any(labels > 4)
            or pairs.ndim != 2 or pairs.shape[1] != 2
            or not np.issubdtype(pairs.dtype, np.integer)
            or np.any(pairs < 0) or np.any(pairs >= len(labels))):
        raise ValueError('finite graded labels and in-range integer pairs are required')
    gaps = labels[pairs[:, 0]].astype(np.float32) - labels[pairs[:, 1]].astype(np.float32)
    if np.any(gaps <= 0):
        raise ValueError('preference pairs must have strictly decreasing labels')
    return gaps


# ---- provided helpers -------------------------------------------------------

def dev_ndcg(scorer: Callable[[np.ndarray], np.ndarray], X, y, qids) -> float:
    """PROVIDED. Mean nDCG@10 of `scorer` over the queries of (X, y, qids). It scores
    WHOLE queries and sorts them -- evaluation is not batched like training."""
    return mean_ndcg_from_scores(scorer(X), y, qids, k=10)


# ---- training ---------------------------------------------------------------

def _validate_dataset(data, name):
    X, y, qids = data
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
    if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
        raise ValueError(f"{name} features must be a nonempty 2-D matrix")
    if y.ndim != 1 or len(y) != len(X) or len(qids) != len(X):
        raise ValueError(f"{name} features, labels, and qids must have equal row counts")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name} features and labels must be finite")
    return X, y, qids


def _batched_scores(network: nn.Module, features: torch.Tensor, batch_size: int) -> np.ndarray:
    """Score preprocessed documents in bounded batches, preserving every row."""
    network.eval()
    scores = np.empty(len(features), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            stop = start + batch_size
            scores[start:stop] = network(features[start:stop]).numpy()
    return scores


def _standardize_batches(standardizer, X, batch_size=4096):
    """Bit-identical staff transform with bounded float64 temporary arrays."""
    result = np.empty(X.shape, dtype=np.float32)
    for start in range(0, len(X), batch_size):
        result[start:start+batch_size] = standardizer.transform(X[start:start+batch_size])
    return result


# CPU matrix products and reductions round differently with different thread counts, so
# two same-seed runs only match bit for bit if they use the same count. The process-wide
# count can change between runs (CPU allocation, or LightGBM resetting the shared OpenMP
# pool), so training always runs single-threaded and then restores the caller's setting.
_TRAIN_THREADS = 1


def train_model(kind: str, train, dev, *, seed: int = 0, epochs: int = 20, batch_size: int = 1024,
                lr: float = 1e-3, pairs_per_query: int = 300, patience: int = 3, hidden=64,
                verbose: bool = False, pair_weighting: str = 'uniform', weight_decay: float = 0.):
    """Train a 'pointwise' or 'pairwise' scorer. train / dev are (X_raw, y, qids)
    tuples. Returns (network, standardizer, history) with the best-dev-nDCG
    weights restored. Only TRAIN statistics are used for standardization. A zero
    learning rate is supported for diagnostics; all counts must be positive.
    Training is pinned to one CPU thread so the same seed gives identical weights
    whatever thread count the surrounding process uses.
    """
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(_TRAIN_THREADS)
    try:
        return _train_model(kind, train, dev, seed=seed, epochs=epochs, batch_size=batch_size, lr=lr,
                            pairs_per_query=pairs_per_query, patience=patience, hidden=hidden,
                            verbose=verbose, pair_weighting=pair_weighting, weight_decay=weight_decay)
    finally:
        torch.set_num_threads(previous_threads)


def _train_model(kind, train, dev, *, seed, epochs, batch_size, lr, pairs_per_query, patience, hidden,
                 verbose, pair_weighting, weight_decay):
    if kind not in ("pointwise", "pairwise"):
        raise ValueError("kind must be 'pointwise' or 'pairwise'")
    if pair_weighting not in ('uniform', 'ndcg', 'label_gap') or (kind != 'pairwise' and pair_weighting != 'uniform'):
        raise ValueError('pair_weighting must be uniform, or ndcg/label_gap for pairwise training')
    for name, value in (("epochs", epochs), ("batch_size", batch_size), ("patience", patience)):
        if not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isfinite(lr) or lr < 0:
        raise ValueError("lr must be finite and nonnegative")
    if not isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    if kind == "pairwise" and (not isinstance(pairs_per_query, (int, np.integer)) or pairs_per_query <= 0):
        raise ValueError("pairs_per_query must be a positive integer for pairwise training")
    X, y, q = _validate_dataset(train, "train")
    Xd, yd, qd = _validate_dataset(dev, "dev")
    if X.shape[1] != Xd.shape[1]:
        raise ValueError("train and dev must have the same feature dimension")
    set_seed(seed)
    standardizer = Standardizer().fit(X)              # fit on TRAIN only
    Xt = torch.from_numpy(_standardize_batches(standardizer, X))
    Xdt = torch.from_numpy(_standardize_batches(standardizer, Xd))  # cache once, not once per epoch
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    network = ScoringNetwork(X.shape[1], hidden)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.RandomState(seed)

    history = []
    best_ndcg, best_state, stale = -float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        network.train()
        if kind == "pairwise":
            pairs = make_pairs(q, y, pairs_per_query, rng)
            if not len(pairs):
                raise ValueError("pairwise training needs at least one strictly ordered within-query pair")
            order = rng.permutation(len(pairs))
            if pair_weighting == 'ndcg':
                weights = ndcg_pair_weights(_batched_scores(network, Xt, batch_size), y, q, pairs)
                network.train()
                if not np.any(weights > 0):
                    raise ValueError('sampled pairs have zero nDCG weight; increase pairs_per_query')
            elif pair_weighting == 'label_gap':
                weights = label_gap_pair_weights(y, pairs)
        else:
            order = rng.permutation(len(Xt))
        total_loss = 0.0
        total_mass = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if kind == "pairwise":
                batch = torch.from_numpy(pairs[indices])
                if pair_weighting != 'uniform':
                    batch_weights = torch.from_numpy(weights[indices])
                    loss = weighted_pairwise_step(network, optimizer, Xt[batch[:, 0]], Xt[batch[:, 1]], batch_weights)
                    mass = float(batch_weights.sum())
                else:
                    loss = pairwise_step(network, optimizer, Xt[batch[:, 0]], Xt[batch[:, 1]])
                    mass = len(indices)
            else:
                batch = torch.from_numpy(indices)
                loss = pointwise_step(network, optimizer, Xt[batch], yt[batch])
                mass = len(indices)
            total_loss += loss * mass
            total_mass += mass
        # Batches only bound network memory. Metrics still evaluate complete
        # query rankings after all document scores have been assembled.
        ndcg = mean_ndcg_from_scores(_batched_scores(network, Xdt, batch_size), yd, qd, k=10)
        history.append({"epoch": epoch, "train_loss": total_loss / total_mass, "dev_ndcg@10": ndcg})
        if verbose:
            print(f"{kind} epoch={epoch} train_loss={history[-1]['train_loss']:.6f} dev_ndcg@10={ndcg:.6f}", flush=True)
        if ndcg > best_ndcg:
            best_ndcg, best_state, stale = ndcg, copy.deepcopy(network.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    network.load_state_dict(best_state)
    network.eval()
    return network, standardizer, history
