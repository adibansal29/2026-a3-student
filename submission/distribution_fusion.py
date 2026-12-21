"""Optional hand-written score-distribution fusion; no learned query features."""
import numpy as np


def normalize_score_distribution(values,method='zscore'):
    """Normalize one candidate-pool channel; constants contribute zero.

    Clipped DBSF variants use sample-SD endpoints mean +/- 2 or 3 sigma;
    zscore is ranking-equivalent to the original unclipped DBSF remap.
    IQR uses median/IQR, clipped at +/-3, with range fallback for sparse data.
    Rescaling before moments avoids overflow while preserving affine invariance.
    """
    if method not in ('zscore','dbsf2','dbsf3','iqr'):raise ValueError('unknown distribution normalization')
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('finite score vector required')
    if len(x)<2 or np.all(x==x[0]):return np.zeros(len(x),dtype=np.float64)
    x=x/np.max(np.abs(x))
    if method=='iqr':
        q1,median,q3=np.quantile(x,[.25,.5,.75]);scale=q3-q1
        if scale==0:scale=float(np.max(x)-np.min(x))
        z=(x-median)/scale
        return .5+np.clip(z,-3,3)/6
    std=float(x.std(ddof=1))
    if std==0:return np.zeros(len(x),dtype=np.float64)
    z=(x-x.mean())/std
    if method=='zscore':return z
    sigma=2. if method=='dbsf2' else 3.
    return np.clip(.5+z/(2*sigma),0,1)


def distribution_scores(base_scores,weights,method='zscore'):
    """Return fixed weighted scores in candidate order using per-query moments."""
    channels=list(weights);w=np.asarray([weights[k] for k in channels],dtype=np.float64)
    if not channels or not np.isfinite(w).all() or np.any(w<0) or not 0<float(w.sum())<np.inf:
        raise ValueError('finite nonnegative weights with positive sum required')
    ids=list(base_scores);scores=np.zeros(len(ids),dtype=np.float64)
    for channel,weight in zip(channels,w/w.sum()):
        try:values=[base_scores[d][channel] for d in ids]
        except KeyError as exc:raise ValueError('every weighted channel must be present') from exc
        scores+=weight*normalize_score_distribution(values,method)
    return dict(zip(ids,map(float,scores)))
