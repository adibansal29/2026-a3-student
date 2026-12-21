"""A foreign symmetric ranker must preserve float32 scoring in native trees."""
import copy
import numpy as np
import lightgbm as lgb
import pytest

NAMES = ['qf2_raw_0', 'qf2_rank_0', 'qf2_minmax_0']


def document(depth=3, nan='AsFalse', scale=1.25, bias=-.3):
    return {'features_info': {'float_features': [
        {'feature_index': i, 'flat_feature_index': flat, 'feature_id': NAMES[flat],
         'nan_value_treatment': nan} for i, flat in enumerate([2, 0, 1])]},
        'model_info': {'params': {'loss_function': {'type': 'YetiRank', 'params': {'mode': 'NDCG'}}}},
        'scale_and_bias': [scale, [bias]],
        'oblivious_trees': [
            {'splits': [{'split_type': 'FloatFeature', 'float_feature_index': j % 3,
                         'border': float(np.float32((j-1)/2))} for j in range(depth)],
             'leaf_values': (np.arange(2**depth, dtype=float)/7-1).tolist(),
             'leaf_weights': [1.]*(2**depth)},
            {'splits': None, 'leaf_values': [.125], 'leaf_weights': [12.]}]}


def reference(doc, X, prefix=None):
    features = {f['feature_index']: f for f in doc['features_info']['float_features']}
    total = np.zeros(len(X))
    for tree in doc['oblivious_trees'][:prefix]:
        index = np.zeros(len(X), dtype=np.int64)
        for bit, split in enumerate(tree.get('splits') or []):
            f = features[split['float_feature_index']]
            values = X[:, f['flat_feature_index']]
            right = values > split['border']
            if f['nan_value_treatment'] == 'AsTrue': right |= np.isnan(values)
            index += right.astype(np.int64)*(2**bit)
        total += np.array(tree['leaf_values'])[index]
    return doc['scale_and_bias'][0]*total + doc['scale_and_bias'][1][0]


@pytest.mark.parametrize('depth', [0, 1, 3, 5])
@pytest.mark.parametrize('nan', ['AsFalse', 'AsTrue', 'AsIs'])
def test_symmetric_bits_scaling_bias_missing_and_native_reload(tmp_path, depth, nan):
    from scripts.convert_symmetric_ranker import convert_symmetric_rankers
    doc = document(depth, nan); before = copy.deepcopy(doc)
    X = np.random.default_rng(6).normal(size=(250, 3)).astype(np.float32)
    X = np.vstack([X, np.full((1, 3), np.nan), np.full((1, 3), np.inf), np.full((1, 3), -np.inf),
                   np.full((1, 3), .5), np.full((1, 3), np.nextafter(np.float32(.5), np.float32(np.inf)))])
    model = convert_symmetric_rankers([doc], NAMES)
    path = tmp_path/'model.txt'; model.save_model(str(path))
    restored = lgb.Booster(model_file=str(path))
    np.testing.assert_allclose(restored.predict(X, num_threads=1), reference(doc, X), rtol=0, atol=2e-14)
    assert restored.num_trees() == 2
    assert restored.feature_name() == NAMES
    assert doc == before


def test_weighted_foreign_parents_and_prefix_preserve_each_bias():
    from scripts.convert_symmetric_ranker import convert_symmetric_rankers
    a, b = document(3), document(2, 'AsTrue', -.5, .8)
    X = np.random.default_rng(4).normal(size=(90, 3)).astype(np.float32)
    model = convert_symmetric_rankers([a, b], NAMES, weights=[1, 3], num_iteration=1)
    expected = .25*reference(a, X, 1)+.75*reference(b, X, 1)
    np.testing.assert_allclose(model.predict(X, num_threads=1), expected, rtol=0, atol=2e-14)


@pytest.mark.parametrize('problem', ['categorical', 'nonranking', 'unknown_feature', 'wrong_leaf_count',
                                    'nonfinite_leaf', 'multiple_outputs', 'wrong_feature_names'])
def test_unsupported_or_ambiguous_foreign_models_are_rejected(problem):
    from scripts.convert_symmetric_ranker import convert_symmetric_rankers
    doc = document(); names = list(NAMES)
    if problem == 'categorical': doc['features_info']['categorical_features'] = [{'flat_feature_index': 0}]
    elif problem == 'nonranking': doc['model_info']['params']['loss_function']['type'] = 'RMSE'
    elif problem == 'unknown_feature': doc['oblivious_trees'][0]['splits'][0]['float_feature_index'] = 99
    elif problem == 'wrong_leaf_count': doc['oblivious_trees'][0]['leaf_values'].pop()
    elif problem == 'nonfinite_leaf': doc['oblivious_trees'][0]['leaf_values'][0] = float('nan')
    elif problem == 'multiple_outputs': doc['scale_and_bias'][1] = [0, 1]
    else: names[0] = 'different_0'
    with pytest.raises(ValueError): convert_symmetric_rankers([doc], names)


@pytest.mark.parametrize('foreign_first', [False, True])
def test_custom_ranker_mean_requires_explicit_opt_in_and_preserves_identity(foreign_first):
    from scripts.convert_symmetric_ranker import convert_symmetric_rankers
    from scripts.merge_lambdamart import merge_boosters
    foreign = convert_symmetric_rankers([document()], NAMES)
    rng = np.random.default_rng(30); X = rng.normal(size=(120, 3)).astype(np.float32)
    native = lgb.train(dict(objective='lambdarank', num_leaves=5, min_data_in_leaf=3,
        num_threads=1, verbosity=-1), lgb.Dataset(X, label=rng.integers(0, 4, 120),
        group=[20]*6, feature_name=NAMES), num_boost_round=4)
    parents = [foreign, native] if foreign_first else [native, foreign]
    with pytest.raises(ValueError): merge_boosters(parents)
    expected = .75*parents[0].predict(X, num_threads=1)+.25*parents[1].predict(X, num_threads=1)
    combined = merge_boosters(parents, weights=[3, 1], allow_custom_ranking=True)
    np.testing.assert_allclose(combined.predict(X, num_threads=1), expected, rtol=0, atol=2e-14)


def test_custom_opt_in_does_not_admit_regression_models():
    from scripts.merge_lambdamart import merge_boosters
    X = np.arange(90, dtype=float).reshape(30, 3)
    regression = lgb.train(dict(objective='regression', num_threads=1, verbosity=-1),
        lgb.Dataset(X, label=np.arange(30)), num_boost_round=2)
    with pytest.raises(ValueError): merge_boosters([regression], allow_custom_ranking=True)
