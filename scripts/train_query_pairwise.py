"""Optional relevance-only query-batched RankNet/LambdaRank training.

Uniform and top-rank samples form deliberately different training terms.
Each informative query contributes one normalized loss, regardless of its
document/pair count. Rank weights refresh at every batch. Export is still
the pristine staff plain-ReLU-MLP format; no runtime wrapper is required.
"""
import argparse
import copy
import json
from math import isfinite
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from harness.metrics import mean_ndcg_from_scores
from harness.neural import ScoringNetwork,save_scorer
from harness.preprocessing import Standardizer
from scripts.baseline_utils import cache_split,query_blocks
from submission.pointwise_pairwise import (make_pairs,ndcg_pair_weights,set_seed,
    _validate_dataset,_standardize_batches,_batched_scores)


def sample_top_pairs(scores,labels,limit,rng,*,top_k=20):
    """Unique strict preference pairs touching a current top-k document.

    Uses O(top_k * query length) candidates, never a full-query square matrix.
    A pair touching two selected top documents is enumerated only once.
    """
    scores,labels=np.asarray(scores),np.asarray(labels)
    if (scores.ndim!=1 or labels.shape!=scores.shape or not np.isfinite(scores).all()
            or not np.isfinite(labels).all() or np.any(labels<0) or np.any(labels>4)
            or not isinstance(limit,(int,np.integer)) or limit<0
            or not isinstance(top_k,(int,np.integer)) or top_k<=0):
        raise ValueError('finite aligned scores/graded labels and integer sampling bounds required')
    empty=np.empty((0,2),dtype=np.int64)
    if not limit or len(scores)<2:return empty
    top=np.argsort(-scores,kind='stable')[:top_k]
    selected=np.zeros(len(scores),dtype=bool);selected[top]=True
    positions=np.arange(len(scores));parts=[]
    for i in top:
        others=np.flatnonzero((labels!=labels[i]) & (~selected | (positions>i)))
        if len(others):
            preferred=np.where(labels[i]>labels[others],i,others)
            other=np.where(labels[i]>labels[others],others,i)
            parts.append(np.column_stack((preferred,other)))
    if not parts:return empty
    pairs=np.concatenate(parts).astype(np.int64,copy=False)
    if len(pairs)>limit:pairs=pairs[rng.choice(len(pairs),size=limit,replace=False)]
    return pairs


def _query_loss(scores,labels,uniform_pairs,metric_pairs,metric_weight,k):
    if not isfinite(metric_weight) or not 0<=metric_weight<=1:
        raise ValueError('metric_weight must be between zero and one')
    labels=np.asarray(labels)
    if scores.ndim!=1 or labels.shape!=tuple(scores.shape):
        raise ValueError('one-dimensional aligned scores and labels required')
    zero=scores.sum()*0
    def losses(pairs):
        pairs=np.asarray(pairs)
        if (pairs.ndim!=2 or pairs.shape[1]!=2 or not np.issubdtype(pairs.dtype,np.integer)
                or np.any(pairs<0) or np.any(pairs>=len(labels))
                or np.any(labels[pairs[:,0]]<=labels[pairs[:,1]])):
            raise ValueError('strict preferred-first local pairs required')
        return torch.nn.functional.softplus(scores[pairs[:,1]]-scores[pairs[:,0]])
    u=losses(uniform_pairs);plain=u.mean() if len(u) else zero
    if metric_weight==0:return plain,0,0
    m=losses(metric_pairs)
    weights=ndcg_pair_weights(scores.detach().numpy(),labels,np.zeros(len(labels),dtype=np.int8),np.asarray(metric_pairs),k=k)
    mass=float(weights.sum());active=int(np.count_nonzero(weights))
    weighted=(m*torch.from_numpy(weights)).sum()/mass if mass>0 else zero
    return (1-metric_weight)*plain+metric_weight*weighted,active,len(weights)


def query_pair_loss(scores,labels,uniform_pairs,metric_pairs,*,metric_weight=.5,k=10):
    """One query's convex mixture; rank-dependent weights have no gradients."""
    return _query_loss(scores,labels,uniform_pairs,metric_pairs,metric_weight,k)[0]


def train_query_model(train,dev,*,seed=0,epochs=32,queries_per_batch=8,lr=.001,
                      pairs_per_query=300,patience=6,hidden=64,metric_weight=.5,
                      top_fraction=.5,top_k=20,verbose=False,fixed_epochs=False,
                      initial_scorer=None,input_noise=0.):
    """Fit TRAIN, stop on disjoint validation queries, return best staff MLP.

    This is an optional trainer. The textbook graded loss, sampling, update
    functions and the legacy train_model defaults remain unchanged.
    With fixed_epochs=True, dev must be None and the last epoch is returned.
    Choose that duration using separate validation before a final pooled fit.
    An optional (network, standardizer) starts a fixed continuation, preserving
    its affine statistics and frozen parameters without mutating that parent.
    """
    for value in [epochs,queries_per_batch,patience,top_k]:
        if not isinstance(value,(int,np.integer)) or value<=0:raise ValueError('positive integer counts required')
    if (not isinstance(pairs_per_query,(int,np.integer)) or pairs_per_query<2
            or not isfinite(lr) or lr<0 or not isfinite(metric_weight) or not 0<=metric_weight<=1
            or not isfinite(top_fraction) or not 0<top_fraction<1):
        raise ValueError('invalid learning rate, mixture or pair budget')
    if not isinstance(fixed_epochs,bool):raise ValueError('fixed_epochs must be boolean')
    # Optional regularizer: Gaussian noise (in standardized units) added to each training
    # batch's inputs only. Scoring, validation and the exported network never see it.
    if not isfinite(input_noise) or input_noise<0:raise ValueError('input_noise must be finite and nonnegative')
    if (dev is None)!=fixed_epochs:
        raise ValueError('validation must be absent exactly when fixed_epochs=True')
    if initial_scorer is not None and not fixed_epochs:
        raise ValueError('initial_scorer requires explicit fixed-epoch fitting')
    X,y,q=_validate_dataset(train,'train')
    if not fixed_epochs:
        V,vy,vq=_validate_dataset(dev,'validation')
        if X.shape[1]!=V.shape[1]:raise ValueError('feature widths must match')
        if set(q)&set(vq):raise ValueError('training and validation query IDs must be disjoint')
        list(query_blocks(vq))
    blocks=list(query_blocks(q))
    if not any(np.ptp(y[a:b])>0 for _,a,b in blocks):raise ValueError('training needs strict preference pairs')
    set_seed(seed);rng=np.random.RandomState(seed)
    if initial_scorer is None:
        net=ScoringNetwork(X.shape[1],hidden);std=Standardizer().fit(X)
    else:
        if not isinstance(initial_scorer,(tuple,list)) or len(initial_scorer)!=2:
            raise ValueError('aligned plain network and standardizer required')
        parent,scaler=initial_scorer
        if (not isinstance(parent,ScoringNetwork) or parent.net[0].in_features!=X.shape[1]
                or not isinstance(scaler,Standardizer)
                or np.shape(scaler.mean)!=(X.shape[1],) or np.shape(scaler.std)!=(X.shape[1],)
                or not np.isfinite(scaler.mean).all() or not np.isfinite(scaler.std).all()
                or np.any(np.asarray(scaler.std)<=0)
                or any(not torch.isfinite(p).all() for p in parent.parameters())):
            raise ValueError('finite aligned plain network and positive affine scales required')
        net=copy.deepcopy(parent)
        std=Standardizer(np.array(scaler.mean,copy=True),np.array(scaler.std,copy=True))
    Xt=torch.from_numpy(_standardize_batches(std,X))
    if not fixed_epochs:Vt=torch.from_numpy(_standardize_batches(std,V))
    optimizer=torch.optim.Adam(net.parameters(),lr=lr)
    noise_gen=torch.Generator().manual_seed(int(seed)+7919)
    best=-float('inf');state=None;stale=0;history=[]
    for epoch in range(1,epochs+1):
        net.train();order=rng.permutation(len(blocks));total=0.;used=0;active=0;metric_total=0
        for start in range(0,len(order),queries_per_batch):
            chosen=[blocks[i] for i in order[start:start+queries_per_batch]]
            indices=np.concatenate([np.arange(a,b) for _,a,b in chosen])
            inputs=Xt[indices]
            if input_noise>0:inputs=inputs+input_noise*torch.randn(inputs.shape,generator=noise_gen)
            optimizer.zero_grad(set_to_none=True);batch_scores=net(inputs);terms=[];offset=0
            for _,a,b in chosen:
                local=batch_scores[offset:offset+b-a];offset+=b-a
                if np.ptp(y[a:b])==0:continue
                uniform_count=pairs_per_query if metric_weight==0 else max(1,int(round(pairs_per_query*(1-top_fraction))))
                uniform=make_pairs(np.zeros(b-a,dtype=np.int8),y[a:b],uniform_count,rng)
                metric=sample_top_pairs(local.detach().numpy(),y[a:b],pairs_per_query-uniform_count,rng,top_k=top_k) if metric_weight>0 else np.empty((0,2),dtype=np.int64)
                term,n,den=_query_loss(local,y[a:b],uniform,metric,metric_weight,10)
                active+=n;metric_total+=den
                if not torch.isfinite(term):raise ValueError('nonfinite query loss')
                terms.append(term)
            if terms:
                loss=torch.stack(terms).mean()
                # A zero-metric-only batch must not move through Adam momentum.
                if loss.detach().item()>0:
                    loss.backward();optimizer.step()
                    total+=loss.item()*len(terms);used+=len(terms)
        row={'epoch':epoch,'train_loss':total/max(used,1),
             'queries_with_gradient':used,'metric_active_pair_fraction':active/max(metric_total,1)}
        if not fixed_epochs:
            scores=_batched_scores(net,Vt,4096)
            ndcg=mean_ndcg_from_scores(scores,vy,vq,k=10)
            row['dev_ndcg@10']=ndcg
        history.append(row)
        if verbose:print(json.dumps(history[-1]),flush=True)
        if fixed_epochs:continue
        if ndcg>best:best=ndcg;state=copy.deepcopy(net.state_dict());stale=0
        else:
            stale+=1
            if stale>=patience:break
        net.train()
    if not fixed_epochs:net.load_state_dict(state)
    net.eval()
    return net,std,history


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='configs/other_tracks_focus.json')
    ap.add_argument('--profile',choices=['uniform','mixed','metric'],required=True)
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--out',required=True)
    args=ap.parse_args()
    # Match the fixed CPU budget used by the experiment workers.
    torch.set_num_threads(1)
    cfg=json.loads(Path(args.config).read_text());spec=json.loads(Path(cfg['data_config']).read_text())
    data={}
    for split in ['train','dev']:
        item=spec['data'][split]
        data[split]=cache_split(ROOT/item['path'],ROOT/spec['cache_dir']/split,n_features=item['features'],
             expected_rows=item['rows'],expected_sha256=item['sha256'])
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    p=next(p for p in cfg['pairwise']['profiles'] if p['id']==args.profile)
    net,std,history=train_query_model(data['train'],data['dev'],seed=args.seed,verbose=True,
                                     **cfg['pairwise']['common'],metric_weight=p['metric_weight'])
    save_scorer(str(out/'pairwise_model.pt'),net,std)
    (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')


if __name__=='__main__':main()
