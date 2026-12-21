"""Offline feature-space embedding must preserve real native tree predictions."""
import lightgbm as lgb
import numpy as np
import pytest


def parent():
    rng = np.random.RandomState(17)
    X = rng.normal(size=(120, 3)).astype(np.float32)
    X[::7, 1] = np.nan
    model = lgb.train({'objective':'lambdarank','num_threads':1,'verbose':-1,
                       'num_leaves':7,'min_data_in_leaf':2,'deterministic':True},
                      lgb.Dataset(X,label=np.tile([0,1,2,3],30),group=[12]*10),num_boost_round=7)
    return model, X


def test_feature_reindexing_preserves_nan_and_numeric_predictions_after_reload(tmp_path):
    from scripts.merge_lambdamart import reindex_booster_features
    model, X = parent()
    before = model.model_to_string()
    target = np.full((len(X), 7), -999., dtype=np.float32)
    target[:, [5, 0, 3]] = X
    names = [f'extended_{i}' for i in range(7)]
    embedded = reindex_booster_features(model, names, [5, 0, 3])
    path = tmp_path/'embedded.txt'
    embedded.save_model(str(path))
    loaded = lgb.Booster(model_file=str(path))
    assert loaded.feature_name() == names
    assert loaded.num_trees() == 7
    assert loaded.params['num_threads'] == 4
    np.testing.assert_array_equal(loaded.predict(target,num_threads=1),model.predict(X,num_threads=1))
    assert model.model_to_string() == before


def test_embedded_parents_can_be_combined_by_existing_native_merger():
    from scripts.merge_lambdamart import merge_boosters, reindex_booster_features
    model, X = parent()
    names = [f'extended_{i}' for i in range(6)]
    a = reindex_booster_features(model,names,[0,1,2])
    b = reindex_booster_features(model,names,[3,4,5])
    target = np.column_stack((X, X[::-1]))
    expected = .25*model.predict(X,num_threads=1)+.75*model.predict(X[::-1],num_threads=1)
    merged = merge_boosters([a,b],weights=[1,3])
    np.testing.assert_allclose(merged.predict(target,num_threads=1),expected,atol=2e-14,rtol=0)


@pytest.mark.parametrize('mapping', [[0,0,1], [0,1], [-1,1,2], [0,1,5], [0,1,2.0], [False,1,2]])
def test_invalid_feature_mapping_is_rejected(mapping):
    from scripts.merge_lambdamart import reindex_booster_features
    model, _ = parent()
    with pytest.raises(ValueError):
        reindex_booster_features(model,['a','b','c','d'],mapping)


@pytest.mark.parametrize('names', [['a','a','c'], ['a','bad name','c'], ['a','b\nc','c']])
def test_duplicate_or_unsafe_feature_names_are_rejected(names):
    from scripts.merge_lambdamart import reindex_booster_features
    model, _ = parent()
    with pytest.raises(ValueError):
        reindex_booster_features(model,names,[0,1,2])


def test_feature_embedding_refuses_non_lambdamart_models():
    from scripts.merge_lambdamart import reindex_booster_features
    X = np.arange(30,dtype=np.float32).reshape(10,3)
    model = lgb.train({'objective':'regression','num_threads':1,'verbose':-1,'min_data_in_leaf':1},
                      lgb.Dataset(X,label=np.arange(10)),num_boost_round=2)
    with pytest.raises(ValueError):
        reindex_booster_features(model,['a','b','c'],[0,1,2])
