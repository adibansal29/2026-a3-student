"""Balanced original-feature groups for offline ranker ensembles.

Every original feature is omitted by exactly one parent. Its corresponding
raw/rank/normalized columns are always retained or omitted together. No labels
or global RNG state enter this construction.
"""
import numpy as np


def balanced_feature_subspaces(width, views, *, parents=3, seed=0):
    values=(width,views,parents)
    if (any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) for v in values)
            or views<1 or parents<2 or width<parents):
        raise ValueError('integer dimensions, positive views, and width >= parents >= 2 required')
    partitions=np.array_split(np.random.default_rng(seed).permutation(width),parents)
    masks=[]
    for omitted in partitions:
        keep=np.ones(width,dtype=bool);keep[omitted]=False
        columns=np.flatnonzero(keep)
        masks.append(np.concatenate([columns+block*width for block in range(views)]))
    return masks
