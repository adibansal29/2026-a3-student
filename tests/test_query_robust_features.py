"""Median/IQR distances augment existing label-free query features."""
import lightgbm as lgb
import numpy as np
import pytest
from submission import query_features as qf, ranking

MODE = 'raw_rank_minmax_robust'


def test_median_iqr_distance_clips_extremes_and_preserves_existing_blocks():
    X = np.array([[0], [1], [2], [3], [100]], dtype=np.float32)
    before = X.copy(); actual = qf.transform_query_features(X, MODE)
    np.testing.assert_array_equal(actual[:, :3], qf.transform_query_features(X, 'raw_rank_minmax'))
    np.testing.assert_array_equal(actual[:, 3], [-1, -.5, 0, .5, 5])
    np.testing.assert_array_equal(X, before)
    assert actual.dtype == np.float32


def test_zero_iqr_uses_observed_range_and_constants_are_zero():
    X = np.array([[0, 7], [0, 7], [0, 7], [0, 7], [10, 7]], dtype=np.float32)
    np.testing.assert_array_equal(qf.transform_query_features(X, MODE)[:, -2:], [[0,0]]*4+[[1,0]])


def test_missing_and_infinite_values_do_not_enter_robust_statistics():
    X = np.array([[1,np.nan,4], [3,np.nan,np.inf], [5,np.nan,np.nan],
                  [np.inf,np.nan,4], [-np.inf,np.nan,4]], dtype=np.float32)
    actual = qf.transform_query_features(X, MODE)[:, -3:]
    np.testing.assert_allclose(actual, [[-1,np.nan,0],[0,np.nan,np.nan],
        [1,np.nan,np.nan],[np.nan,np.nan,0],[np.nan,np.nan,0]], equal_nan=True)


@pytest.mark.parametrize('rows', [0, 1])
def test_empty_and_singleton_query_shapes(rows):
    X = np.full((rows, 3), 8.)
    out = qf.transform_query_features(X, MODE)
    assert out.shape == (rows, 12)
    if rows: np.testing.assert_array_equal(out[:, -3:], 0)


def test_float32_extreme_ranges_do_not_overflow():
    X = np.array([[-3e38], [0], [3e38]], dtype=np.float32)
    with np.errstate(all='raise'):
        actual = qf.transform_query_features(X, MODE)
    np.testing.assert_array_equal(actual[:, -1], [-1,0,1])


def test_query_local_statistics_and_permutation_equivariance():
    X = np.array([[0,1],[2,3],[5,8],[12,21]],dtype=np.float32)
    first = qf.transform_query_features(X, MODE)
    order = [3,1,0,2]
    np.testing.assert_array_equal(qf.transform_query_features(X[order], MODE), first[order])
    # An unrelated query call must not affect an earlier query's output.
    qf.transform_query_features(X*100+7, MODE)
    np.testing.assert_array_equal(qf.transform_query_features(X, MODE), first)


@pytest.mark.parametrize('width', [1, 7, 136])
def test_new_schema_round_trips_and_old_schema_remains_exact(width):
    names = qf.query_feature_names(width, MODE)
    assert qf.infer_query_feature_mode(names) == (MODE, width)
    assert len(names) == 4*width
    assert qf.infer_query_feature_mode(qf.query_feature_names(width, 'raw_rank_minmax')) == ('raw_rank_minmax', width)


def test_malformed_reserved_robust_schema_is_rejected():
    with pytest.raises(ValueError): qf.infer_query_feature_mode(['qf3_raw_0','qf3_bad_0'])


def test_native_entrypoint_uses_new_schema_without_hardcoded_width(tmp_path):
    from scripts.reproduce_recovery import transform_grouped
    rng = np.random.default_rng(5); X = rng.normal(size=(120,3)).astype(np.float32)
    y = (X[:,0] > X[:,1]).astype(int)*3; q = np.repeat(np.arange(6),20)
    transformed = transform_grouped(X, q, MODE)
    model = lgb.train(dict(objective='lambdarank',num_leaves=7,min_data_in_leaf=3,
        num_threads=1,verbosity=-1),lgb.Dataset(transformed,label=y,group=[20]*6,
        feature_name=qf.query_feature_names(3,MODE)),num_boost_round=7)
    path = tmp_path/'model.txt';model.save_model(str(path));ranking.prepare(str(path))
    ids = [str(i) for i in range(20)]; features = {str(i): X[i].tolist() for i in range(20)}
    actual = ranking.rerank_with_ltr('opaque',ids,features,20)
    expected = model.predict(transformed[:20],num_threads=1)
    order = np.argsort(-expected,kind='stable')
    assert [i for i,_ in actual] == [ids[i] for i in order]
    np.testing.assert_allclose([v for _,v in actual],expected[order],rtol=0,atol=2e-14)
