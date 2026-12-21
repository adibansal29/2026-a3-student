"""Distance-preserving query features and serialized, model-selected inference."""
import lightgbm as lgb
import numpy as np
import pytest

from scripts.reproduce_recovery import transform_grouped
from submission import query_features as qf, ranking


def test_rank_minmax_preserves_distances_ties_and_constant_columns():
    values = np.array([[10, 7], [20, 7], [20, 7], [50, 7]], dtype=np.float32)
    actual = qf.transform_query_features(values, 'rank_minmax')
    np.testing.assert_array_equal(actual, [
        [0, .5, 0, .5], [.5, .5, .25, .5],
        [.5, .5, .25, .5], [1, .5, 1, .5]])
    np.testing.assert_array_equal(values, [[10, 7], [20, 7], [20, 7], [50, 7]])
    assert actual.dtype == np.float32


def test_raw_rank_minmax_retains_raw_columns_in_declared_order():
    np.testing.assert_array_equal(
        qf.transform_query_features([[2], [3], [6]], 'raw_rank_minmax'),
        [[2, 0, 0], [3, .5, .25], [6, 1, 1]])


@pytest.mark.parametrize('mode', ['rank_minmax', 'raw_rank_minmax'])
def test_new_modes_handle_missing_singleton_and_empty_queries(mode):
    values = np.array([[5, np.nan, 2], [np.nan, np.nan, np.nan], [10, np.nan, np.nan]])
    result = qf.transform_query_features(values, mode)
    np.testing.assert_allclose(result[:, -3:], [
        [0, np.nan, .5], [np.nan, np.nan, np.nan], [1, np.nan, np.nan]], equal_nan=True)
    width = 6 if mode == 'rank_minmax' else 9
    assert qf.transform_query_features(np.empty((0, 3)), mode).shape == (0, width)
    np.testing.assert_array_equal(qf.transform_query_features([[2, 9]], mode)[0, -4:], [.5]*4)


def test_minmax_ignores_nonfinite_values_without_overflowing_large_ranges():
    values = np.array([[-3e38, -np.inf], [0, 3], [3e38, np.inf]], dtype=np.float32)
    with np.errstate(all='raise'):
        result = qf.transform_query_features(values, 'rank_minmax')
    np.testing.assert_allclose(result[:, -2:], [[0, np.nan], [.5, .5], [1, np.nan]], equal_nan=True)


def test_relative_features_are_affine_invariant_and_row_permutation_equivariant():
    values = np.array([[-3, 5], [1, 1], [4, 8], [1, 5]], dtype=np.float32)
    actual = qf.transform_query_features(values, 'rank_minmax')
    np.testing.assert_allclose(actual,
        qf.transform_query_features(values*[10, .5]+[27, -9], 'rank_minmax'), atol=1e-7)
    np.testing.assert_array_equal(actual[[2, 0, 3, 1]],
        qf.transform_query_features(values[[2, 0, 3, 1]], 'rank_minmax'))


@pytest.mark.parametrize('mode,expanded', [('rank_minmax', 10), ('raw_rank_minmax', 15)])
def test_range_schema_round_trips_without_fixed_input_width(mode, expanded):
    names = qf.query_feature_names(5, mode)
    assert len(names) == expanded
    assert qf.infer_query_feature_mode(names) == (mode, 5)


@pytest.mark.parametrize('names', [
    ['qf2_rank_0', 'qf2_minmax_1'],
    ['qf2_raw_0', 'qf2_minmax_0'],
    ['qf2_rank_0', 'Column_1'],
])
def test_malformed_new_reserved_schemas_raise(names):
    with pytest.raises(ValueError):
        qf.infer_query_feature_mode(names)


@pytest.mark.parametrize('mode', ['rank_minmax', 'raw_rank_minmax'])
def test_grouped_transform_uses_only_each_complete_query(mode):
    actual = transform_grouped(np.array([[2.], [3.], [6.], [100.], [200.]]),
                               np.array([1, 1, 1, 2, 2]), mode)
    expected_relative = [[0, 0], [.5, .25], [1, 1], [0, 0], [1, 1]]
    np.testing.assert_array_equal(actual[:, -2:], expected_relative)


@pytest.mark.parametrize('mode', ['rank_minmax', 'raw_rank_minmax'])
def test_prepared_range_model_matches_hand_transformed_native_prediction(tmp_path, mode):
    relative = np.tile([[0, 0], [.5, .25], [1, 1]], (10, 1))
    inputs = relative if mode == 'rank_minmax' else np.column_stack((np.tile([2, 3, 6], 10), relative))
    model = lgb.train({'objective': 'lambdarank', 'num_leaves': 3, 'min_data_in_leaf': 1,
                       'num_threads': 1, 'verbosity': -1},
                      lgb.Dataset(inputs, label=np.tile([0, 1, 2], 10), group=[3]*10,
                                  feature_name=qf.query_feature_names(1, mode)), num_boost_round=5)
    path = tmp_path/'model.txt'
    model.save_model(str(path))
    ranking.prepare(str(path))
    result = ranking.rerank_with_ltr('ignored', ['a', 'b', 'c', 'b'],
                                    {'a': [2.], 'b': [3.], 'c': [6.]}, 3)
    assert [doc for doc, _ in result] == ['c', 'b', 'a']
    np.testing.assert_allclose([score for _, score in result],
                               model.predict(inputs[:3], num_threads=1)[::-1], atol=1e-12)
