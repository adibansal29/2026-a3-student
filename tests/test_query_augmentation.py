"""Training query views retain provenance and never reuse full-query ranks."""
import numpy as np
import pytest

from scripts import reproduce_recovery as recovery
from scripts.baseline_utils import query_blocks
from submission.query_features import transform_query_features


def augment(*args, **kwargs):
    # Resolve at call time so missing implementation produces a useful red test.
    return recovery.augment_training_queries(*args, **kwargs)


def sample():
    X = np.arange(60, dtype=np.float32).reshape(30, 2)
    return X, np.arange(30) % 5, np.repeat(['alpha', 'beta', 'gamma'], 10)


def test_views_keep_original_rows_and_aligned_labels_without_replacement():
    X, y, q = sample()
    features, labels, groups, source = augment(X, y, q, seed=7)
    np.testing.assert_array_equal(source[:30], np.arange(30))
    np.testing.assert_array_equal(labels, y[source])
    assert features.shape == (51, 4)
    blocks = list(query_blocks(groups))
    assert [b-a for _, a, b in blocks] == [10, 10, 10, 7, 7, 7]
    for _, a, b in blocks:
        assert len(np.unique(source[a:b])) == b-a
        assert len(np.unique(q[source[a:b]])) == 1
        assert np.all(np.diff(source[a:b]) > 0)
        np.testing.assert_array_equal(features[a:b, :2], X[source[a:b]])


def test_sampled_query_ranks_are_recomputed_in_each_view():
    X, y, q = sample()
    features, _, groups, source = augment(X, y, q, seed=9)
    for _, a, b in query_blocks(groups):
        # Seven selected documents must span rank 0 through 1, irrespective of
        # which positions they held among the ten original documents.
        np.testing.assert_array_equal(features[a:b],
            transform_query_features(X[source[a:b]], 'raw_rank'))
        np.testing.assert_array_equal(features[[a, b-1], -2:], [[0, 0], [1, 1]])


def test_sampling_is_reproducible_and_independent_of_labels_and_query_names():
    X, y, q = sample()
    one = augment(X, y, q, seed=13, copies=2)
    two = augment(X, 4-y, np.repeat([100, 3, -8], 10), seed=13, copies=2)
    np.testing.assert_array_equal(one[0], two[0])
    np.testing.assert_array_equal(one[2], two[2])
    np.testing.assert_array_equal(one[3], two[3])
    np.testing.assert_array_equal(two[1], (4-y)[two[3]])
    assert not np.array_equal(one[3], augment(X, y, q, seed=14, copies=2)[3])


def test_inputs_remain_unchanged_and_subsets_cannot_include_heldout_rows():
    X, y, q = sample()
    saved = [a.copy() for a in (X, y, q)]
    features, labels, groups, source = augment(X[:20], y[:20], q[:20], seed=2)
    assert source.max() < 20
    assert len(list(query_blocks(groups))) == 4
    np.testing.assert_array_equal(labels, y[source])
    for actual, before in zip((X, y, q), saved):
        np.testing.assert_array_equal(actual, before)


def test_tiny_queries_are_not_duplicated_and_empty_input_is_supported():
    features, labels, groups, source = augment(
        np.arange(6, dtype=np.float32)[:, None], np.arange(6), [1, 2, 2, 3, 3, 3])
    assert [b-a for _, a, b in query_blocks(groups)] == [1, 2, 3, 2]
    assert source.shape == (8,)
    for actual, shape in zip(augment(np.empty((0, 2)), [], []), [(0, 4), (0,), (0,), (0,)]):
        assert actual.shape == shape


def test_zero_copies_is_the_original_grouped_transform():
    X, y, q = sample()
    features, labels, groups, source = augment(X, y, q, copies=0)
    np.testing.assert_array_equal(features, recovery.transform_grouped(X, q, 'raw_rank'))
    np.testing.assert_array_equal(labels, y)
    np.testing.assert_array_equal(source, np.arange(len(X)))
    assert [b-a for _, a, b in query_blocks(groups)] == [10, 10, 10]


@pytest.mark.parametrize('kwargs', [
    {'fraction': 0}, {'fraction': 1}, {'fraction': float('nan')},
    {'copies': -1}, {'copies': 1.5}, {'copies': True}, {'seed': -1},
])
def test_invalid_sampling_controls_raise(kwargs):
    with pytest.raises(ValueError):
        augment(*sample(), **kwargs)


@pytest.mark.parametrize('X,y,q', [
    ([[1], [2], [3]], [0, 1, 2], [1, 2, 1]),
    ([[1], [2]], [0], [1, 1]),
    ([[1], [2]], [0, 1], [[1], [1]]),
    ([1, 2], [0, 1], [1, 1]),
    (np.empty((2, 0)), [0, 1], [1, 1]),
    ([[1], [2]], [0, float('nan')], [1, 1]),
])
def test_malformed_training_rows_raise(X, y, q):
    with pytest.raises(ValueError):
        augment(X, y, q)


def test_frozen_reproduction_fits_requested_views_and_matches_native_training(tmp_path):
    import lightgbm as lgb
    from scripts.lambdamart_utils import default_params, group_sizes
    from submission.query_features import query_feature_names
    X, y, q = sample()
    train = X, y, q
    dev = X+1, y, np.char.add('dev-', q)
    choice = {'mode': 'raw_rank', 'seeds': [2], 'trees': 8,
              'params': {'num_leaves': 5, 'min_data_in_leaf': 2},
              'augmentation': {'copies': 1, 'fraction': .7}}
    report = recovery.fit_frozen_family(train, dev, choice, tmp_path/'fit')
    assert report['fit_rows'] == 60
    assert report['parents'][0]['fitting_rows'] == 102
    assert report['parents'][0]['fitting_queries'] == 12
    pool = tuple(np.concatenate([a, b]) for a, b in zip(train, dev))
    features, labels, groups, _ = augment(*pool, seed=2)
    expected = lgb.train(default_params(seed=2, num_threads=4, **choice['params']),
        lgb.Dataset(features, label=labels, group=group_sizes(groups),
                    feature_name=query_feature_names(2, 'raw_rank')), num_boost_round=8)
    actual = lgb.Booster(model_file=str(tmp_path/'fit/model.txt'))
    np.testing.assert_array_equal(actual.predict(features, num_threads=1),
                                  expected.predict(features, num_threads=1))


def test_train_only_augmented_reproduction_does_not_fit_dev_labels(tmp_path):
    X, y, q = sample()
    dev = X+1, y, np.char.add('dev-', q)
    choice = {'mode': 'raw_rank', 'seeds': [3], 'trees': 5,
              'params': {'num_leaves': 3, 'min_data_in_leaf': 2},
              'augmentation': {'copies': 1, 'fraction': .7}}
    first = recovery.fit_frozen_family((X, y, q), dev, choice, tmp_path/'first', fit_dev=False)
    second = recovery.fit_frozen_family((X, y, q), (dev[0], 4-y, dev[2]), choice,
                                        tmp_path/'second', fit_dev=False)
    assert first['parents'][0]['fitting_rows'] == 51
    assert not first['dev_is_in_sample'] and not second['dev_is_in_sample']
    assert (tmp_path/'first/model.txt').read_bytes() == (tmp_path/'second/model.txt').read_bytes()
