"""Offline numeric XGBoost rank:ndcg trees to native LightGBM identity trees.

Inputs must use canonicalize_dense_features before fitting the source model.
It matches native LightGBM's dense-input zero tolerance (1e-35). Reserved
query-feature schemas already emit float32, and native prediction applies its
own zero tolerance, so no extra runtime dependency or preprocessing is needed.
XGBoost's strict '<' split becomes '<= predecessor_float32(threshold)'.
Missing routes and every serialized float32 leaf are preserved. Native double
accumulation differs from XGBoost's float32 summation by rounding, so real-model
score and ranking parity must also be measured before deployment. No XGBoost
import or runtime dependency is needed to convert or score the native result.
"""
import json
import re
import numpy as np
import lightgbm as lgb


def canonicalize_dense_features(X):
    """Copy float32 inputs, matching LightGBM's omission of |x| <= 1e-35."""
    with np.errstate(over='raise',invalid='raise'):
        try:out=np.array(X,dtype=np.float32,copy=True)
        except FloatingPointError as exc:raise ValueError('float32 feature overflow') from exc
    if out.ndim!=2 or np.isinf(out).any():raise ValueError('finite or NaN feature matrix required')
    cutoff=np.float32(1e-35)
    # This float32 cutoff rounds above the native double tolerance. A strict
    # comparison therefore selects exactly the representable values <= 1e-35.
    assert float(cutoff)>1e-35
    out[np.abs(out)<cutoff]=0.
    return out


def _number(value):
    value=float(value)
    if not np.isfinite(value):raise ValueError('finite numeric model values required')
    return format(value,'.17g')


def convert_xgboost_ranker(document,feature_names,*,num_iteration=None):
    """Convert one scalar, numeric gbtree ranker; reject ambiguous model forms."""
    names=list(feature_names)
    if (not names or len(set(names))!=len(names)
            or any(not isinstance(n,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',n) for n in names)):
        raise ValueError('nonempty safe unique feature names required')
    learner=document.get('learner',{});param=learner.get('learner_model_param',{})
    if (learner.get('objective',{}).get('name')!='rank:ndcg'
            or int(param.get('num_feature',0))!=len(names)
            or int(param.get('num_target',1))!=1 or int(param.get('num_class',0))!=0
            or learner.get('feature_names') not in (None,[],names)
            or any(t=='c' for t in learner.get('feature_types',[]))):
        raise ValueError('aligned scalar numeric rank:ndcg model required')
    gb=learner.get('gradient_booster',{});model=gb.get('model',{});trees=model.get('trees',[])
    if (gb.get('name')!='gbtree' or not trees
            or int(model.get('gbtree_model_param',{}).get('num_parallel_tree',1))!=1
            or len(model.get('tree_info',[]))!=len(trees) or any(model['tree_info'])
            or model.get('iteration_indptr',list(range(len(trees)+1)))!=list(range(len(trees)+1))):
        raise ValueError('one scalar gbtree per iteration required')
    if num_iteration is not None and (type(num_iteration) is not int or not 1<=num_iteration<=len(trees)):
        raise ValueError('prefix must select existing positive iterations')
    base=param.get('base_score','0')
    base=json.loads(base) if isinstance(base,str) else base
    if isinstance(base,list):
        if len(base)!=1:raise ValueError('scalar base score required')
        base=base[0]
    base=float(np.float32(base));_number(base)
    blocks=[]
    for ordinal,tree in enumerate(trees[:num_iteration]):
        p=tree.get('tree_param',{});size=int(p.get('num_nodes',0))
        if (size<1 or int(p.get('num_deleted',0))!=0 or int(p.get('size_leaf_vector',1))!=1
                or int(p.get('num_feature',len(names)))!=len(names)
                or tree.get('categories') or tree.get('categories_nodes')):
            raise ValueError('complete scalar numeric tree required')
        keys=['left_children','right_children','split_indices','split_conditions','default_left','split_type','sum_hessian','loss_changes']
        if any(not isinstance(tree.get(k),list) or len(tree[k])!=size for k in keys):
            raise ValueError('aligned tree arrays required')
        if any(tree['split_type']) or any(v not in (0,1) for v in tree['default_left']):
            raise ValueError('numeric splits and Boolean missing routes required')
        left,right,features,thresholds,decisions,gains,weights,values,leafweights=([] for _ in range(9))
        visited=set()
        def visit(node,depth):
            if type(node) is not int or not 0<=node<size or node in visited or depth>64:
                raise ValueError('connected acyclic bounded tree required')
            visited.add(node);a,b=tree['left_children'][node],tree['right_children'][node]
            condition=float(np.float32(tree['split_conditions'][node]));_number(condition)
            h=float(tree['sum_hessian'][node]);_number(h)
            if h<0:raise ValueError('nonnegative Hessian required')
            if a==-1 and b==-1:
                index=len(values);values.append(condition+(base if ordinal==0 else 0.));leafweights.append(h)
                return ~index
            if a==-1 or b==-1:raise ValueError('two children required for a split')
            feature=tree['split_indices'][node]
            if type(feature) is not int or not 0<=feature<len(names):raise ValueError('split feature outside schema')
            index=len(features);features.append(feature);left.append(0);right.append(0)
            with np.errstate(over='ignore'):
                threshold=float(np.nextafter(np.float32(condition),np.float32(-np.inf)))
            if not np.isfinite(threshold):threshold=float(np.nextafter(np.float64(condition),-np.inf))
            thresholds.append(threshold);decisions.append(10 if tree['default_left'][node] else 8)
            gain=float(tree['loss_changes'][node]);_number(gain);gains.append(max(gain,0.));weights.append(h)
            left[index]=visit(a,depth+1);right[index]=visit(b,depth+1)
            return index
        visit(0,0)
        if len(visited)!=size:raise ValueError('orphan nodes are unsupported')
        integers=lambda a:' '.join(str(int(v)) for v in a)
        numbers=lambda a:' '.join(_number(v) for v in a)
        n=len(features)
        fields=[f'Tree={ordinal}',f'num_leaves={len(values)}','num_cat=0',
            'split_feature='+integers(features),'split_gain='+numbers(gains),
            'threshold='+numbers(thresholds),'decision_type='+integers(decisions),
            'left_child='+integers(left),'right_child='+integers(right),
            'leaf_value='+numbers(values),'leaf_weight='+numbers(leafweights),
            'leaf_count='+integers([0]*len(values)),'internal_value='+numbers([0.]*n),
            'internal_weight='+numbers(weights),'internal_count='+integers([0]*n),
            'is_linear=0','shrinkage=1']
        blocks.append('\n'.join(fields)+'\n\n\n')
    header=('tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n'
        f'max_feature_idx={len(names)-1}\nobjective=custom\nfeature_names={" ".join(names)}\n'
        'feature_infos='+' '.join(['none']*len(names))+'\n'
        'tree_sizes='+' '.join(str(len(b.encode())) for b in blocks)+'\n\n')
    footer='end of trees\n\nparameters:\n[num_threads: 4]\nend of parameters\n\npandas_categorical:null\n'
    native=lgb.Booster(model_str=header+''.join(blocks)+footer)
    if native.num_trees()!=len(blocks) or native.feature_name()!=names:raise ValueError('native model shape changed')
    return native
