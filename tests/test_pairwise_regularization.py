"""Part 11: preference weighting, optimizer regularization and artifact safety."""
import numpy as np
import pytest
import torch

from submission import pointwise_pairwise as pp


def fixture_data():
    rng = np.random.RandomState(13)
    X = rng.randn(24, 4).astype(np.float32)
    return X, np.tile([0, 1, 2, 4], 6), np.repeat(np.arange(6), 4)


def test_label_gap_weights_follow_preferences_and_keep_the_textbook_loss_plain():
    # Reversing the subtraction, weighting ties, or mutating RankNet breaks this.
    weights = pp.label_gap_pair_weights([0, 1, 4, 2], np.array([[2, 0], [2, 1], [3, 1]]))
    np.testing.assert_array_equal(weights, [4, 3, 1])
    preferred = torch.tensor([0., 1., -1.], requires_grad=True)
    other = torch.zeros(3)
    actual = pp.weighted_ranknet_loss(preferred, other, torch.from_numpy(weights))
    assert actual.item() == pytest.approx((4*np.log(2)+3*np.logaddexp(0, -1)+np.logaddexp(0, 1))/8)
    assert pp.ranknet_loss(preferred, other).item() == pytest.approx(
        (np.log(2)+np.logaddexp(0, -1)+np.logaddexp(0, 1))/3)


@pytest.mark.parametrize('labels,pairs', [
    ([0, 4], [[0, 1]]), ([1, 1], [[0, 1]]), ([0, np.nan], [[1, 0]]),
    ([0, 5], [[1, 0]]), ([0, 4], [[1, -1]]), ([0, 4], [[2, 0]]),
    ([0, 4], [[1., 0.]]),
])
def test_label_gap_weights_reject_malformed_preferences(labels, pairs):
    with pytest.raises(ValueError):
        pp.label_gap_pair_weights(labels, np.asarray(pairs))


@pytest.mark.parametrize('value', [-1., float('nan'), float('inf')])
def test_negative_or_nonfinite_optimizer_decay_is_rejected(value):
    with pytest.raises(ValueError):
        pp.train_model('pairwise', fixture_data(), fixture_data(), weight_decay=value)


def test_zero_decay_preserves_default_and_positive_decay_changes_real_training():
    torch.set_num_threads(1)
    data = fixture_data()
    opts = dict(seed=4, epochs=2, batch_size=16, hidden=[8], patience=2)
    default, _, history = pp.train_model('pairwise', data, data, **opts)
    zero, _, again = pp.train_model('pairwise', data, data, weight_decay=0., **opts)
    assert history == again
    assert all(torch.equal(a, b) for a, b in zip(default.parameters(), zero.parameters()))
    regularized, _, _ = pp.train_model('pairwise', data, data, weight_decay=.1, **opts)
    assert any(not torch.equal(a, b) for a, b in zip(default.parameters(), regularized.parameters()))


def test_label_gap_training_is_seeded_and_uses_only_training_statistics(tmp_path):
    torch.set_num_threads(1)
    train = fixture_data()
    dev = train[0]+3, train[1], train[2]
    opts = dict(seed=5, epochs=3, batch_size=16, hidden=[8, 4], patience=3,
                pair_weighting='label_gap', weight_decay=.001)
    one, standard, history = pp.train_model('pairwise', train, dev, **opts)
    two, _, repeated = pp.train_model('pairwise', train, dev, **opts)
    assert history == repeated
    assert all(torch.equal(a, b) for a, b in zip(one.parameters(), two.parameters()))
    np.testing.assert_array_equal(standard.mean, train[0].mean(axis=0))
    pp.save_scorer(str(tmp_path/'pairwise.pt'), one, standard)
    np.testing.assert_array_equal(pp.make_scorer(one, standard)(dev[0]),
                                  pp.load_scorer(str(tmp_path/'pairwise.pt'))(dev[0]))
    with pytest.raises(ValueError):
        pp.train_model('pointwise', train, dev, **opts)
