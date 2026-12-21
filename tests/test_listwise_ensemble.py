"""Native ranking objectives share identity scoring, even when losses differ."""
import lightgbm as lgb
import numpy as np
import pytest


def parent(objective, seed=0):
    rng = np.random.default_rng(19)
    X = rng.normal(size=(300, 5)).astype(np.float32)
    X[::13, 2] = np.nan
    y = (np.nan_to_num(X[:, 0]) + X[:, 1] > 0).astype(int) * 2
    model = lgb.train(dict(objective=objective, num_leaves=7,
        min_data_in_leaf=5, learning_rate=.08, seed=seed,
        objective_seed=seed, num_threads=1, verbosity=-1),
        lgb.Dataset(X, label=y, group=[25]*12), num_boost_round=13)
    return model, X


@pytest.mark.parametrize('objectives', [
    ['rank_xendcg', 'rank_xendcg'],
    ['lambdarank', 'rank_xendcg'],
    ['rank_xendcg', 'lambdarank'],
])
def test_native_mean_of_listwise_objectives_is_exact_and_nonmutating(tmp_path, objectives):
    from scripts.merge_lambdamart import merge_boosters
    models = [parent(o, i)[0] for i, o in enumerate(objectives)]
    X = np.vstack([parent(objectives[0])[1], np.zeros((1, 5)), np.full((1, 5), np.nan)])
    original = [m.model_to_string() for m in models]
    expected = .25*models[0].predict(X, num_threads=1, num_iteration=8) + .75*models[1].predict(X, num_threads=1, num_iteration=8)
    model = merge_boosters(models, weights=[1, 3], num_iteration=8)
    path = tmp_path/'model.txt'
    model.save_model(str(path))
    restored = lgb.Booster(model_file=str(path))
    np.testing.assert_allclose(restored.predict(X, num_threads=1), expected, rtol=0, atol=2e-14)
    assert restored.dump_model()['objective'] == objectives[0]
    assert restored.num_trees() == 16
    assert [m.model_to_string() for m in models] == original


def test_listwise_feature_embedding_preserves_missing_routes():
    from scripts.merge_lambdamart import reindex_booster_features
    model, X = parent('rank_xendcg')
    original = model.model_to_string()
    indices = [4, 2, 6, 0, 1]
    target = np.zeros((len(X), 7), dtype=np.float32)
    target[:, indices] = X
    restored = reindex_booster_features(model, ['feature_'+str(i) for i in range(7)], indices)
    np.testing.assert_allclose(restored.predict(target, num_threads=1), model.predict(X, num_threads=1), rtol=0, atol=2e-14)
    assert restored.dump_model()['objective'] == 'rank_xendcg'
    assert model.model_to_string() == original
