"""Bounded TRAIN-only selection of hand-written four-channel fusion policies.

No DEV path is accepted. A separate post-selection audit reports DEV. The fixed
grid is evaluated query by query, keeping memory independent of feature width.
Outer fold choices use only the other folds; final policy uses all TRAIN queries.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np

from harness.feature_names import BASE_RANKER_CHANNELS
from scripts.baseline_utils import file_sha256, query_blocks
from scripts.experiment_runner import query_fold_ids, summarize_folds
from scripts.run_baselines import process_memory
from submission.fusion import _normalized_weights, weighted_fusion_scores


CHANNELS=list(BASE_RANKER_CHANNELS)
METRICS=['ndcg@10','map@10']


def candidate_grid(units=8):
    if not isinstance(units,int) or units<1 or units>16:
        raise ValueError('simplex resolution must be between 1 and 16')
    weights=[]
    for a in range(units+1):
        for b in range(units-a+1):
            for c in range(units-a-b+1):
                weights.append(dict(zip(CHANNELS,[a/units,b/units,c/units,(units-a-b-c)/units])))
    policies=[]
    for method,constant in [('combsum',60.),('rrf',0.),('rrf',10.),('rrf',30.),('rrf',60.)]:
        for w in weights:
            identifier=method+(f'-c{constant:g}' if method=='rrf' else '')+'-w'+'-'.join(str(round(v*units)) for v in w.values())
            policies.append({'id':identifier,'method':method,'c':constant,'weights':w})
    policies.append({'id':'combmnz-equal','method':'combmnz','c':60.,'weights':dict.fromkeys(CHANNELS,.25)})
    return policies


def _compile_policies(candidates):
    weights=[]
    for policy in candidates:
        weighted_fusion_scores({},policy['weights'],policy['method'],policy.get('c',60.))
        if set(policy['weights'])-set(CHANNELS):
            raise ValueError('unknown base-ranker channel')
        normalized=_normalized_weights(policy['weights'])
        weights.append([normalized.get(name,0.) for name in CHANNELS])
    weights=np.asarray(weights,dtype=np.float64)
    families={}
    for i,p in enumerate(candidates):
        key=(p['method'],p.get('c',60.) if p['method']=='rrf' else 60.)
        families.setdefault(key,[]).append(i)
    return weights,families


def _score_matrix(X,weights,families):
    """Same operation order as weighted_fusion_scores, batched across policies."""
    count=len(X)
    if not count or X.shape!=(count,4) or not np.isfinite(X).all():
        raise ValueError('one nonempty finite four-channel query is required')
    result=np.zeros((count,len(weights)),dtype=np.float64)
    normalized=np.zeros_like(X,dtype=np.float64)
    ranks=np.empty_like(X,dtype=np.int64)
    for j in range(4):
        values=X[:,j];lo,hi=float(values.min()),float(values.max())
        if hi!=lo:
            span=hi-lo
            if np.isfinite(span):
                normalized[:,j]=(values-lo)/span
            else:
                scale=max(abs(lo),abs(hi));lower,upper=lo/scale,hi/scale
                normalized[:,j]=(values/scale-lower)/(upper-lower)
        order=np.argsort(-values,kind='stable')
        ranks[order,j]=np.arange(1,count+1)
    for (method,constant),indices in families.items():
        part=np.zeros((count,len(indices)),dtype=np.float64)
        counts=np.zeros_like(part,dtype=np.int64) if method=='combmnz' else None
        for j in range(4):
            w=weights[indices,j]
            if method=='rrf':
                part+=w[None,:]/(constant+ranks[:,j,None])
            else:
                part+=normalized[:,j,None]*w[None,:]
                if counts is not None:
                    counts+=(normalized[:,j,None]>0)&(w[None,:]>0)
        if counts is not None:
            part*=counts
        result[:,indices]=part
    return result


def _scores(X,candidates):
    return _score_matrix(X,*_compile_policies(candidates))


def _query_metrics(scores,labels):
    labels=np.asarray(labels)
    if labels.shape!=(len(scores),) or not np.isfinite(labels).all() or np.any(labels!=np.floor(labels)) or np.any((labels<0)|(labels>4)):
        raise ValueError('labels must be integer grades from 0 to 4')
    top=min(10,len(labels))
    order=np.argsort(-scores,axis=0,kind='stable')[:top]
    discounts=1./np.log2(np.arange(2,top+2))
    gains=np.exp2(labels)-1.
    ideal=float(np.dot(np.sort(gains)[::-1][:top],discounts))
    ndcg=np.sum(gains[order]*discounts[:,None],axis=0)/ideal if ideal>0 else np.zeros(scores.shape[1])
    # Equivalent summation paths can put a perfect ranking one ULP above 1.
    ndcg=np.clip(ndcg,0.,1.)
    relevant=labels[order]>0
    denominator=int(np.count_nonzero(labels>0))
    ap=np.sum(relevant*np.cumsum(relevant,axis=0)/np.arange(1,top+1)[:,None],axis=0)/denominator if denominator else np.zeros(scores.shape[1])
    return ndcg,ap


def score_query(X,labels,candidates):
    return _query_metrics(_scores(np.asarray(X,dtype=np.float64),candidates),labels)


def select_policies(ndcg,ap,candidates,fold_ids):
    ndcg,ap,fold_ids=np.asarray(ndcg),np.asarray(ap),np.asarray(fold_ids)
    if ndcg.shape!=ap.shape or ndcg.ndim!=2 or ndcg.shape!=(len(fold_ids),len(candidates)) or not np.isfinite(ndcg).all() or not np.isfinite(ap).all():
        raise ValueError('parallel finite query/candidate metric matrices are required')
    folds=sorted(set(fold_ids.tolist()))
    if len(folds)<2:
        raise ValueError('at least two query folds are required')
    def choose(rows):
        means,aps=ndcg[rows].mean(axis=0),ap[rows].mean(axis=0)
        return max(range(len(candidates)),key=lambda i:(means[i],aps[i],-i))
    all_rows=np.ones(len(fold_ids),dtype=bool)
    winner=choose(all_rows)
    def record(fold,index):
        train=fold_ids!=fold;validation=~train
        return {'fold':int(fold),'selected_id':candidates[index]['id'],
                'train':{'ndcg@10':float(ndcg[train,index].mean()),'map@10':float(ap[train,index].mean())},
                'validation':{'ndcg@10':float(ndcg[validation,index].mean()),'map@10':float(ap[validation,index].mean())}}
    nested=[record(f,choose(fold_ids!=f)) for f in folds]
    summaries=[]
    for i,policy in enumerate(candidates):
        summary=summarize_folds([record(f,i) for f in folds])
        summaries.append({'policy':policy,'train_all':{'ndcg@10':float(ndcg[:,i].mean()),'map@10':float(ap[:,i].mean())},
                          'validation_std_ddof1':summary['validation_std_ddof1']})
    ranking=sorted(range(len(candidates)),key=lambda i:(summaries[i]['train_all']['ndcg@10'],summaries[i]['train_all']['map@10'],-i),reverse=True)
    return {'selected_policy':candidates[winner],
            'selected_policy_train':summaries[winner]['train_all'],
            'selected_policy_cv':summarize_folds([record(f,winner) for f in folds]),
            'selected_policy_cv_role':'model-selection evidence; weights chosen on all TRAIN',
            'nested_selection':summarize_folds(nested),
            'nested_selection_role':'each outer validation fold excluded from its own policy choice',
            'ranked_candidates':[summaries[i] for i in ranking]}


def evaluate_grid(channels,labels,qids,candidates,folds=5,seed=0,progress=False):
    if len(channels)!=len(labels) or len(labels)!=len(qids) or not candidates:
        raise ValueError('parallel rows and nonempty candidates are required')
    names,assigned=query_fold_ids(qids,k=folds,seed=seed)
    ndcg=np.empty((len(names),len(candidates)),dtype=np.float64)
    ap=np.empty_like(ndcg)
    compiled=_compile_policies(candidates)
    for i,(qid,a,b) in enumerate(query_blocks(qids)):
        if qid!=str(names[i]):
            raise ValueError('unexpected query order')
        ndcg[i],ap[i]=_query_metrics(_score_matrix(np.asarray(channels[a:b],dtype=np.float64),*compiled),labels[a:b])
        if progress and (i+1)%500==0:
            print(f'scored {i+1}/{len(names)} TRAIN queries across {len(candidates)} policies',flush=True)
    return {'ndcg':ndcg,'map':ap,'query_ids':[str(q) for q in names],'fold_ids':assigned,
            'selection':select_policies(ndcg,ap,candidates,assigned)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-cache',required=True)
    parser.add_argument('--expected-source-sha256',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--units',type=int,default=8)
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    started=time.perf_counter();cache=Path(args.train_cache);out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        raise FileExistsError('completed search output already exists')
    manifest=json.loads((cache/'manifest.json').read_text())
    if manifest['source_sha256']!=args.expected_source_sha256:
        raise ValueError('TRAIN source checksum does not match')
    for name,expected in manifest['cache_sha256'].items():
        if file_sha256(cache/name)!=expected:
            raise ValueError(f'cache checksum mismatch: {name}')
    X,y,qids=(np.load(cache/name,mmap_mode='r',allow_pickle=False) for name in ['X.npy','y.npy','qids.npy'])
    if X.shape!=(manifest['rows'],manifest['n_features']) or y.shape!=(len(X),) or qids.shape!=(len(X),):
        raise ValueError('cache shape mismatch')
    if X.shape[1]<max(BASE_RANKER_CHANNELS.values()):
        raise ValueError('MSLR feature layout is required')
    channels=np.asarray(X[:,[j-1 for j in BASE_RANKER_CHANNELS.values()]],dtype=np.float64)
    candidates=candidate_grid(args.units)
    result=evaluate_grid(channels,y,qids,candidates,args.folds,args.seed,progress=True)
    np.save(out/'ndcg.npy',result.pop('ndcg'),allow_pickle=False)
    np.save(out/'map.npy',result.pop('map'),allow_pickle=False)
    result['fold_ids']=result['fold_ids'].tolist()
    policy=result['selection']['selected_policy']
    policy_payload={'policy':policy,'selection_split':'TRAIN only','objective':'mean query nDCG@10; MAP@10 breaks ties',
                    'train_source_sha256':manifest['source_sha256'],'seed':args.seed,'folds':args.folds,
                    'candidates_evaluated':len(candidates)}
    (out/'selected_policy.json').write_text(json.dumps(policy_payload,indent=2,allow_nan=False)+'\n')
    result.update(status='complete',selection_split='TRAIN only; no DEV input accepted',
                  candidates_evaluated=len(candidates),rows=len(y),queries=len(result['query_ids']),
                  source_sha256=manifest['source_sha256'],seconds=time.perf_counter()-started,memory=process_memory(),
                  selected_policy_sha256=file_sha256(out/'selected_policy.json'),
                  metric_arrays={name:file_sha256(out/name) for name in ['ndcg.npy','map.npy']})
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'selected_policy':policy,'train':result['selection']['selected_policy_train'],
                      'nested_selection':result['selection']['nested_selection']['validation_mean'],
                      'seconds':result['seconds'],'memory':result['memory']},indent=2),flush=True)


if __name__=='__main__':
    main()
