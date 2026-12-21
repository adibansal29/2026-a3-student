"""
submission/ranking.py -- your competition entry (assignment Sections 4.2, 5).

    prepare(model_path)
    fuse_candidates(qid, candidate_doc_ids, base_scores, k)   -> Track A
    rerank_with_ltr(qid, candidate_doc_ids, features, k)      -> Tracks B and C

The fusion entry uses TRAIN-selected weighted min-max CombSUM. The LTR entry reranks with the
pre-trained LambdaMART model (submission/model.txt, produced by
scripts/train_model.py). Keep the shape; replace the internals. The harness
never trains anything: prepare() only LOADS the artifact, and must raise if it
is missing (no silent fallback to training or to an untrained model).

Both ranking functions must return at most k (doc_id, score) pairs, best
first, using ONLY doc_ids from `candidate_doc_ids`, with no duplicates.
`base_scores`: {doc_id: {channel: score}} (the 4 named channels).
`features`:    {doc_id: [full feature vector]}.
"""
import os
from typing import Dict, List, Tuple

import numpy as np

from submission.fusion import weighted_fusion_scores
from submission.query_features import infer_query_feature_mode, transform_query_features

_MODEL = None
_FEATURE_SCHEMA = ('raw', 0)

# Selected on all Fold1 TRAIN queries after the fixed query-grouped comparison.
# No DEV labels were used to choose these weights; see configs/fusion_selected.json.
FUSION_METHOD = 'combsum'
FUSION_WEIGHTS = {
    'bm25_whole_document': 0.375,
    'bm25_title': 0.25,
    'lmir_dir_whole_document': 0.375,
    'lmir_jm_whole_document': 0.0,
}


def prepare(model_path: str) -> None:
    global _MODEL, _FEATURE_SCHEMA
    _MODEL = None  # A failed load must not leave a previously loaded model active.
    _FEATURE_SCHEMA = ('raw', 0)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"trained model artifact not found at {model_path!r}; run scripts/train_model.py and "
            f"include the artifact in your submission (grading never retrains)"
        )
    import lightgbm as lgb
    model = lgb.Booster(model_file=model_path)
    schema = infer_query_feature_mode(model.feature_name())
    _MODEL, _FEATURE_SCHEMA = model, schema


def _unique(ids: List[str]) -> List[str]:
    return list(dict.fromkeys(ids))


def fuse_candidates(qid: str, candidate_doc_ids: List[str], base_scores: Dict[str, Dict[str, float]],
                    k: int) -> List[Tuple[str, float]]:
    if k <= 0:
        return []
    ids = _unique(candidate_doc_ids)
    fused = weighted_fusion_scores({d: base_scores[d] for d in ids}, FUSION_WEIGHTS, method=FUSION_METHOD)
    ranked = sorted(ids, key=lambda d: -fused[d])  # stable: ties keep candidate order
    return [(d, fused[d]) for d in ranked[:k]]


def rerank_with_ltr(qid: str, candidate_doc_ids: List[str], features: Dict[str, List[float]],
                    k: int) -> List[Tuple[str, float]]:
    if _MODEL is None:
        raise RuntimeError("call prepare(model_path) first")
    ids = _unique(candidate_doc_ids)
    if not ids or k <= 0:
        return []
    X = np.asarray([features[d] for d in ids], dtype=np.float64)
    mode, width = _FEATURE_SCHEMA
    if X.shape[1] < width:
        X = np.pad(X, ((0, 0), (0, width - X.shape[1])))
    elif X.shape[1] > width:
        # Sparse input may first expose trailing columns after fitting. No
        # learned split can use those unseen columns; omitted columns are zero.
        X = X[:, :width]
    if mode != 'raw':
        X = transform_query_features(X, mode)
    preds = _MODEL.predict(X)
    order = np.argsort(-preds, kind="stable")
    return [(ids[i], float(preds[i])) for i in order[:k]]
