"""Average numeric listwise rankers into one ordinary LightGBM text model.

This is offline algebra, with no fitting or runtime wrapper. Each parent's
leaf outputs are scaled, trees concatenated and byte offsets regenerated.
LightGBM's pristine reader/writer validates and canonicalizes the result.
Training provenance belongs in the separate experiment manifest, since an
average is not the output of a single optimization run.

LambdaRank and XE_NDCG_MART both use identity scoring. Mixed-objective means
retain the first parent's objective tag for native inference; that tag does
not describe the ensemble's training loss. Record all actual parent losses
in the experiment manifest. Other objectives are intentionally rejected.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import lightgbm as lgb
import numpy as np

_RANKING_OBJECTIVES = frozenset(('lambdarank', 'rank_xendcg'))


def _check_tree(node):
    if 'leaf_coeff' in node:
        raise ValueError('linear leaves are not supported')
    if 'left_child' in node:
        if node.get('decision_type') != '<=':
            raise ValueError('only numeric splits are supported')
        _check_tree(node['left_child']); _check_tree(node['right_child'])


def reindex_booster_features(parent, feature_names, feature_indices):
    """Embed a numeric LambdaMART model in a larger/reordered feature space.

    The caller declares the semantic mapping. No split threshold or leaf value
    changes; a pristine reader validates the regenerated native text artifact.
    This permits fixed means across explicitly compatible feature schemas.
    """
    names, indices = list(feature_names), list(feature_indices)
    if (not names or len(set(names)) != len(names)
            or any(not isinstance(n,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',n) for n in names)):
        raise ValueError('target feature names must be unique safe identifiers')
    if (len(indices) != parent.num_feature()
            or any(type(i) is not int or not 0 <= i < len(names) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('feature mapping must be injective with one valid integer per source column')
    dump = parent.dump_model()
    if (dump['num_class'] != 1 or dump['num_tree_per_iteration'] != 1
            or dump['objective'] not in _RANKING_OBJECTIVES or dump.get('average_output',False)
            or parent.pandas_categorical):
        raise ValueError('only numeric additive listwise rankers can be embedded')
    for tree in dump['tree_info']:
        _check_tree(tree['tree_structure'])
    text = parent.model_to_string(num_iteration=-1)
    header = text[:text.index('Tree=')]
    infos = re.search(r'^feature_infos=(.*)$',header,re.M).group(1).split()
    if len(infos) != len(indices):
        raise ValueError('unrecognized feature metadata')
    target_infos = ['none']*len(names)
    for index, info in zip(indices,infos):
        target_infos[index] = info
    replacements = {'max_feature_idx':str(len(names)-1), 'feature_names':' '.join(names),
                    'feature_infos':' '.join(target_infos)}
    for key, value in replacements.items():
        header = re.sub(r'^'+key+r'=.*$',lambda _,k=key,v=value:k+'='+v,header,flags=re.M)
    blocks = re.findall(r'^Tree=\d+\n.*?(?=^Tree=\d+\n|^end of trees$)',text,flags=re.M|re.S)
    if len(blocks) != parent.num_trees():
        raise ValueError('unrecognized LightGBM tree serialization')
    blocks = [re.sub(r'^split_feature=(.*)$',
                    lambda m:'split_feature='+' '.join(str(indices[int(i)]) for i in m.group(1).split()),
                    block,flags=re.M) for block in blocks]
    header = re.sub(r'^tree_sizes=.*$',lambda _:'tree_sizes='+' '.join(
        str(len(block.encode('utf-8'))) for block in blocks),header,flags=re.M)
    footer = 'end of trees\n\nparameters:\n[num_threads: 4]\nend of parameters\n\npandas_categorical:null\n'
    result = lgb.Booster(model_str=header+''.join(blocks)+footer)
    if result.num_trees() != parent.num_trees() or result.feature_name() != names:
        raise ValueError('embedded model changed shape on pristine reload')
    return result


def merge_boosters(parents, weights=None, num_iteration=None, allow_custom_ranking=False):
    """Mean numeric ranking scores; foreign custom identity models need opt-in.

    ``allow_custom_ranking`` is for an offline caller that has independently
    validated the foreign ranking loss and identity prediction transform,
    such as convert_symmetric_rankers. Native regression/classification
    objectives remain rejected. Preserve that provenance in the manifest.
    """
    parents=list(parents)
    if not parents:
        raise ValueError('at least one parent is required')
    values=np.asarray(weights if weights is not None else [1.]*len(parents),dtype=np.float64)
    if (values.shape!=(len(parents),) or not np.isfinite(values).all()
            or np.any(values<0) or not 0<float(values.sum())<np.inf):
        raise ValueError('weights must be finite, nonnegative and have positive sum')
    values=values/values.sum()
    if num_iteration is not None and (type(num_iteration) is not int or num_iteration<1):
        raise ValueError('prefix must be a positive integer')
    header=None; signature=None; blocks=[]
    for parent,weight in zip(parents,values):
        if num_iteration is not None and num_iteration>parent.num_trees():
            raise ValueError('prefix exceeds a parent tree count')
        clone=lgb.Booster(model_str=parent.model_to_string(num_iteration=num_iteration or -1))
        dump=clone.dump_model()
        current=(dump['num_class'],dump['num_tree_per_iteration'],tuple(clone.feature_name()))
        objective = dump.get('objective')
        ranking = objective in _RANKING_OBJECTIVES or (allow_custom_ranking and objective is None)
        if (current[0:2]!=(1,1) or not ranking or dump.get('average_output',False)
                or clone.pandas_categorical):
            raise ValueError('parents must be numeric additive listwise rankers')
        if signature is None:signature=current
        if current!=signature:raise ValueError('incompatible shape or feature order')
        for index,tree in enumerate(dump['tree_info']):
            _check_tree(tree['tree_structure'])
            for leaf in range(tree['num_leaves']):
                clone.set_leaf_output(index,leaf,float(weight)*clone.get_leaf_output(index,leaf))
        text=clone.model_to_string(num_iteration=-1)
        if header is None:header=text[:text.index('Tree=')]
        trees=re.findall(r'^Tree=\d+\n.*?(?=^Tree=\d+\n|^end of trees$)',text,flags=re.M|re.S)
        if len(trees)!=clone.num_trees():raise ValueError('unrecognized LightGBM tree serialization')
        for tree in trees:
            blocks.append(re.sub(r'^Tree=\d+\n','Tree='+str(len(blocks))+'\n',tree,count=1))
    sizes=' '.join(str(len(block.encode('utf-8'))) for block in blocks)
    header=re.sub(r'^tree_sizes=.*$',lambda _:'tree_sizes='+sizes,header,flags=re.M)
    # Deliberately omit any one parent's training-parameter footer. The result
    # is an average of recorded fits, not a newly trained single booster.
    footer='end of trees\n\nparameters:\n[num_threads: 4]\nend of parameters\n\npandas_categorical:null\n'
    result=lgb.Booster(model_str=header+''.join(blocks)+footer)
    if result.num_trees()!=len(blocks):raise ValueError('merged tree count changed on reload')
    return result


def merge_files(sources, destination, weights=None, num_iteration=None):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    sources=[Path(path) for path in sources]
    parents=[lgb.Booster(model_file=str(path)) for path in sources]
    model=merge_boosters(parents,weights=weights,num_iteration=num_iteration)
    payload=model.model_to_string(num_iteration=-1).encode('utf-8')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as stream:stream.write(payload)
    return {'path':str(destination),'sha256':hashlib.sha256(payload).hexdigest(),
            'size_bytes':len(payload),'trees':model.num_trees(),'features':model.num_feature(),
            'parents':[{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'objective':parent.dump_model()['objective']} for path,parent in zip(sources,parents)],
            'weights':(np.asarray(weights if weights is not None else [1.]*len(sources))/
                       np.sum(weights if weights is not None else [1.]*len(sources))).tolist(),
            'parent_prefix':num_iteration,'new_optimization_steps':0}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',nargs='+',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--weights',nargs='+',type=float)
    ap.add_argument('--trees',type=int)
    args=ap.parse_args()
    print(json.dumps(merge_files(args.models,args.out,args.weights,args.trees),indent=2))
