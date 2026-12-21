"""Reproduce a frozen, explicitly declared raw/query-relative tree family."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import lightgbm as lgb
import numpy as np
from scripts.baseline_utils import cache_split, evaluate_scores, file_sha256, query_blocks
from scripts.lambdamart_utils import default_params, group_sizes
from scripts.merge_lambdamart import merge_boosters
from submission.query_features import query_feature_names, transform_query_features


def transform_grouped(X,qids,mode):
    X=np.asarray(X,dtype=np.float32)
    if X.ndim!=2 or len(X)!=len(qids):raise ValueError('features and query rows must align')
    blocks=list(query_blocks(qids))
    if mode=='raw':return X
    result=np.empty((len(X),len(query_feature_names(X.shape[1],mode))),dtype=np.float32)
    for _,a,b in blocks:result[a:b]=transform_query_features(X[a:b],mode)
    return result


def augment_training_queries(X,y,qids,*,fraction=.7,copies=1,seed=0,mode='raw_rank'):
    """Retain originals and add label-independent sampled document views.

    Split the original queries BEFORE calling this function. Only rows supplied
    here can appear in a view. Returned source indices make that provenance
    auditable. Each sampled view is a separate training group, with relative
    features recomputed from its own documents. Opaque input IDs never become
    features. Queries shorter than three documents receive no extra view.

    One output feature allocation avoids stacking full duplicate raw matrices.
    """
    X=np.asarray(X,dtype=np.float32);y=np.asarray(y);qids=np.asarray(qids)
    if (X.ndim!=2 or X.shape[1]==0 or y.ndim!=1 or qids.ndim!=1
            or len(X)!=len(y) or len(y)!=len(qids) or not np.isfinite(y).all()):
        raise ValueError('features, finite labels and query rows must align')
    if (not np.isscalar(fraction) or not np.isfinite(fraction) or not 0<fraction<1
            or isinstance(copies,(bool,np.bool_)) or not isinstance(copies,(int,np.integer)) or copies<0
            or isinstance(seed,(bool,np.bool_)) or not isinstance(seed,(int,np.integer)) or seed<0):
        raise ValueError('fraction must be in (0,1); copies and seed must be nonnegative integers')
    blocks=list(query_blocks(qids))
    sizes=[max(2,min(b-a-1,int(np.ceil(fraction*(b-a))))) if b-a>=3 else 0 for _,a,b in blocks]
    total=len(X)+int(copies)*sum(sizes)
    source=np.empty(total,dtype=np.int64);groups=np.empty(total,dtype=np.int64)
    source[:len(X)]=np.arange(len(X),dtype=np.int64)
    for i,(_,a,b) in enumerate(blocks):groups[a:b]=i
    rng=np.random.default_rng(seed);offset=len(X);view=len(blocks)
    for _ in range(copies):
        for (_,a,b),size in zip(blocks,sizes):
            if not size:continue
            source[offset:offset+size]=a+np.sort(rng.choice(b-a,size=size,replace=False))
            groups[offset:offset+size]=view
            offset+=size;view+=1
    assert offset==total
    transformed=np.empty((total,len(query_feature_names(X.shape[1],mode))),dtype=np.float32)
    for _,a,b in query_blocks(groups):
        transformed[a:b]=transform_query_features(X[source[a:b]],mode)
    return transformed,y[source],groups,source


def fit_frozen_family(train,dev,choice,out_dir,*,fit_dev=True):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    assert not set(train[2]) & set(dev[2]),'TRAIN/DEV query IDs must be disjoint'
    fitting=tuple(np.concatenate((a,b)) for a,b in zip(train,dev)) if fit_dev else train
    X,y,q=fitting;mode=choice['mode'];transformed=transform_grouped(X,q,mode)
    names=query_feature_names(X.shape[1],mode);parents=[];parent_reports=[]
    for seed in choice.get('seeds',[0,1,2]):
        params=default_params(seed=seed,num_threads=4,**dict(choice.get('common',{}),**choice['params']))
        if choice.get('augmentation'):
            fit_X,fit_y,fit_q,_=augment_training_queries(X,y,q,mode=mode,seed=seed,**choice['augmentation'])
        else:fit_X,fit_y,fit_q=transformed,y,q
        parent=lgb.train(params,lgb.Dataset(fit_X,label=fit_y,group=group_sizes(fit_q),feature_name=names),
                         num_boost_round=choice['trees'])
        path=out/f'parent-seed{seed}.txt';parent.save_model(str(path))
        parents.append(parent);parent_reports.append({'seed':seed,'sha256':file_sha256(path),'params':params,
            'fitting_rows':len(fit_y),'fitting_queries':len(group_sizes(fit_q)),
            'augmentation':choice.get('augmentation')})
        del fit_X,fit_y,fit_q
        print(json.dumps({'parent_seed':seed,'trees':parent.num_trees(),'elapsed':time.perf_counter()-begin}),flush=True)
    merged=merge_boosters(parents);path=out/'model.txt';merged.save_model(str(path));loaded=lgb.Booster(model_file=str(path))
    scores=loaded.predict(transformed,num_threads=4)
    expected=np.mean([p.predict(transformed,num_threads=4) for p in parents],axis=0)
    np.testing.assert_allclose(scores,expected,atol=2e-12,rtol=0)
    np.testing.assert_array_equal(scores,merged.predict(transformed,num_threads=4))
    count=len(train[0]);train_scores=scores[:count]
    dev_scores=scores[count:] if fit_dev else loaded.predict(transform_grouped(dev[0],dev[2],mode),num_threads=4)
    report={'status':'complete','choice':choice,'fit_splits':['TRAIN','DEV'] if fit_dev else ['TRAIN'],
        'fit_rows':len(y),'fit_queries':len(set(q)),'dev_is_in_sample':fit_dev,
        'num_trees':loaded.num_trees(),'model_features':loaded.num_feature(),'parents':parent_reports,
        'sha256':file_sha256(path),'size_bytes':path.stat().st_size,
        'merge_max_absolute_error':float(np.max(np.abs(scores-expected))),
        'train':evaluate_scores(train_scores,train[1],train[2]),
        'dev':evaluate_scores(dev_scores,dev[1],dev[2]),'elapsed_seconds':time.perf_counter()-begin}
    np.save(out/'train-scores.npy',train_scores,allow_pickle=False);np.save(out/'dev-scores.npy',dev_scores,allow_pickle=False)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-config',default='configs/initial_baselines.json')
    p.add_argument('--choice',required=True,help='Frozen family/prefix/seed JSON')
    p.add_argument('--out',required=True)
    p.add_argument('--train-only',action='store_true',help='Report DEV without fitting its labels')
    args=p.parse_args();config=json.loads(Path(args.data_config).read_text());data={}
    for split in ['train','dev']:
        item=config['data'][split]
        data[split]=cache_split(ROOT/item['path'],ROOT/config['cache_dir']/split,
            n_features=item['features'],expected_rows=item['rows'],expected_sha256=item['sha256'])
    report=fit_frozen_family(data['train'],data['dev'],json.loads(Path(args.choice).read_text()),args.out,
                             fit_dev=not args.train_only)
    print(json.dumps({k:report[k] for k in ['fit_splits','fit_rows','fit_queries','dev_is_in_sample','sha256']}))


if __name__=='__main__':main()
