"""Export numeric CatBoost ranking trees to ordinary LightGBM text.

Offline conversion only; importing/scoring the result never requires CatBoost.
The input contract is float32 features, as used by our reserved query-feature
schemas. A symmetric tree's split j controls bit j of its leaf index. Expanding
that tree preserves every threshold, missing route, leaf output and affine
scale. The native objective is custom (identity), not a false training-loss tag.
Actual objectives and source hashes belong in the experiment manifest.
"""
import json
import re
import numpy as np
import lightgbm as lgb


_LOSSES = frozenset(('YetiRank', 'YetiRankPairwise', 'LambdaMart',
                     'PairLogit', 'PairLogitPairwise', 'QuerySoftMax'))


def _number(value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError('model numbers must be finite')
    return format(value, '.17g')


def convert_symmetric_rankers(documents, feature_names, weights=None, num_iteration=None):
    """Return an exact fixed mean of scalar, numeric, symmetric ranking models.

    ``num_iteration`` selects the same positive prefix from every source.
    Float features must have matching nonempty IDs, or explicit flat indices
    when IDs are empty. Categorical, text, embedding and asymmetric trees are
    rejected. Counts are advisory; exported prediction requires only splits
    and leaves. Integer source leaf weights retain their document counts.
    """
    documents, names = list(documents), list(feature_names)
    if not documents or not names or len(set(names)) != len(names):
        raise ValueError('nonempty parents and unique feature names required')
    if any(not isinstance(n, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', n) for n in names):
        raise ValueError('unsafe feature name')
    if num_iteration is not None and (type(num_iteration) is not int or num_iteration < 1):
        raise ValueError('prefix must be a positive integer')
    w = np.asarray(weights if weights is not None else [1.]*len(documents), dtype=np.float64)
    if w.shape != (len(documents),) or not np.isfinite(w).all() or np.any(w < 0) or not 0 < w.sum() < np.inf:
        raise ValueError('finite nonnegative weights with positive sum required')
    w = w/w.sum()
    blocks = []
    for doc, weight in zip(documents, w):
        info = doc.get('features_info', {})
        if any(info.get(k) for k in ('categorical_features', 'text_features', 'embedding_features', 'ctrs')):
            raise ValueError('only numeric models are supported')
        params = doc.get('model_info', {}).get('params', {})
        if isinstance(params, str): params = json.loads(params)
        if params.get('loss_function', {}).get('type') not in _LOSSES:
            raise ValueError('source must declare a supported ranking loss')
        features, seen = {}, set()
        for f in info.get('float_features', []):
            index, flat = f.get('feature_index'), f.get('flat_feature_index')
            if (type(index) is not int or type(flat) is not int or index in features
                    or flat in seen or not 0 <= flat < len(names)):
                raise ValueError('ambiguous numeric feature map')
            if f.get('feature_id') and f['feature_id'] != names[flat]:
                raise ValueError('source feature order differs from target')
            treatment = f.get('nan_value_treatment', 'AsIs')
            if treatment not in ('AsFalse', 'AsTrue', 'AsIs'):
                raise ValueError('unknown missing-value treatment')
            features[index] = (flat, treatment); seen.add(flat)
        if len(seen) != len(names):
            raise ValueError('complete numeric feature map required')
        affine = doc.get('scale_and_bias', [1., [0.]])
        if len(affine) != 2 or len(affine[1]) != 1:
            raise ValueError('only scalar output is supported')
        scale, bias = float(affine[0]), float(affine[1][0])
        _number(scale); _number(bias)
        trees = doc.get('oblivious_trees')
        if not isinstance(trees, list) or not trees or (num_iteration and num_iteration > len(trees)):
            raise ValueError('missing symmetric trees or prefix exceeds parent')
        for ordinal, tree in enumerate(trees[:num_iteration]):
            splits = tree.get('splits') or []
            if len(splits) > 10:
                raise ValueError('symmetric tree exceeds supported depth ten')
            leaves = np.asarray(tree.get('leaf_values', []), dtype=np.float64)
            if leaves.shape != (2**len(splits),) or not np.isfinite(leaves).all():
                raise ValueError('leaf shape or value is invalid')
            leaf_weights = np.asarray(tree.get('leaf_weights', [0.]*len(leaves)), dtype=float)
            if leaf_weights.shape != leaves.shape or not np.isfinite(leaf_weights).all() or np.any(leaf_weights < 0):
                raise ValueError('leaf weight shape or value is invalid')
            leaves = weight*(scale*leaves + (bias if ordinal == 0 else 0.))
            split_features, thresholds, decisions, left, right, counts, internal_weights = ([] for _ in range(7))
            def expand(level, bits):
                if level == len(splits):
                    return ~bits, float(leaf_weights[bits])
                s = splits[level]
                if s.get('split_type') != 'FloatFeature' or s.get('float_feature_index') not in features:
                    raise ValueError('unsupported split or missing feature')
                feature, treatment = features[s['float_feature_index']]
                border = float(s['border']); _number(border)
                if float(np.float32(border)) != border:
                    raise ValueError('border must preserve float32 quantization')
                node = len(split_features)
                split_features.append(feature); thresholds.append(border)
                # LightGBM: missing type NaN = 8, default-left bit = 2.
                decisions.append(8 if treatment == 'AsTrue' else 10)
                left.append(0); right.append(0); counts.append(0); internal_weights.append(0.)
                left[node], lw = expand(level+1, bits)
                right[node], rw = expand(level+1, bits | (1 << level))
                internal_weights[node] = lw+rw
                counts[node] = int(lw+rw) if float(lw+rw).is_integer() else 0
                return node, lw+rw
            expand(0, 0)
            def integers(values): return ' '.join(str(int(v)) for v in values)
            def numbers(values): return ' '.join(_number(v) for v in values)
            n = len(split_features)
            fields = [f'Tree={len(blocks)}', f'num_leaves={len(leaves)}', 'num_cat=0',
                'split_feature='+integers(split_features), 'split_gain='+numbers([0.]*n),
                'threshold='+numbers(thresholds), 'decision_type='+integers(decisions),
                'left_child='+integers(left), 'right_child='+integers(right),
                'leaf_value='+numbers(leaves), 'leaf_weight='+numbers(leaf_weights),
                'leaf_count='+integers([int(v) if float(v).is_integer() else 0 for v in leaf_weights]),
                'internal_value='+numbers([0.]*n), 'internal_weight='+numbers(internal_weights),
                'internal_count='+integers(counts), 'is_linear=0', 'shrinkage=1']
            blocks.append('\n'.join(fields)+'\n\n\n')
    header = ('tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n'
              f'max_feature_idx={len(names)-1}\nobjective=custom\nfeature_names={" ".join(names)}\n'
              'feature_infos='+' '.join(['none']*len(names))+'\n'
              'tree_sizes='+' '.join(str(len(b.encode('utf-8'))) for b in blocks)+'\n\n')
    footer = 'end of trees\n\nparameters:\n[num_threads: 4]\nend of parameters\n\npandas_categorical:null\n'
    model = lgb.Booster(model_str=header+''.join(blocks)+footer)
    if model.num_trees() != len(blocks) or model.feature_name() != names:
        raise ValueError('native reader changed exported shape')
    return model
