import numpy as np
import pytest
import torch

from submission import pointwise_pairwise as pp


def test_weighted_loss_and_gradient_match_independent_formula():
    preferred = torch.tensor([2., 0., -3.], dtype=torch.float64, requires_grad=True)
    other = torch.zeros(3, dtype=torch.float64)
    weights = torch.tensor([1., 3., 0.], dtype=torch.float64)
    loss = pp.weighted_ranknet_loss(preferred, other, weights)
    assert loss.item() == pytest.approx((np.logaddexp(0, -2) + 3*np.log(2))/4)
    loss.backward()
    np.testing.assert_allclose(preferred.grad, [-1/(1+np.exp(2))/4, -3/8, 0])
    assert pp.weighted_ranknet_loss(preferred, other, torch.ones(3)).item() == pytest.approx(pp.ranknet_loss(preferred, other).item())


@pytest.mark.parametrize('weights', [[-1., 1.], [float('nan'), 1.], [1.], [[1., 1.]]])
def test_weighted_loss_rejects_invalid_weights(weights):
    with pytest.raises(ValueError):
        pp.weighted_ranknet_loss(torch.zeros(2), torch.zeros(2), torch.tensor(weights))


def test_zero_weight_batch_does_not_apply_adam_momentum():
    torch.manual_seed(0)
    network = pp.ScoringNetwork(2, 4)
    optimizer = torch.optim.Adam(network.parameters(), lr=.01)
    x = torch.ones(3, 2)
    pp.pairwise_step(network, optimizer, x, -x)
    before = [p.detach().clone() for p in network.parameters()]
    loss = pp.weighted_pairwise_step(network, optimizer, x, -x, torch.zeros(3))
    assert loss == 0
    assert all(torch.equal(a, b) for a, b in zip(before, network.parameters()))


def test_delta_ndcg_matches_hand_computed_swaps_and_cutoff():
    pairs = np.array([[1, 0], [2, 0], [1, 2]])
    denominator = 3 + 1/np.log2(3)
    expected = np.array([3*(1-1/np.log2(3)), .5, 2*(1/np.log2(3)-.5)])/denominator
    np.testing.assert_allclose(pp.ndcg_pair_weights([2, 1, 0], [0, 2, 1], ['a']*3, pairs), expected)
    np.testing.assert_allclose(pp.ndcg_pair_weights([2, 1, 0], [0, 2, 1], ['a']*3, pairs, k=1), [1, 1/3, 0])
    # Equal scores use original row order and unrelated query scores cannot change weights.
    np.testing.assert_allclose(pp.ndcg_pair_weights([0, 0, 0, 99], [0, 2, 1, 4], ['a']*3+['b'], pairs), expected)


@pytest.mark.parametrize('pairs', [[[0, 1]], [[1, 3]], [[1, 9]], [[1.5, 0]]])
def test_delta_ndcg_rejects_invalid_preferences(pairs):
    with pytest.raises(ValueError):
        pp.ndcg_pair_weights([2, 1, 0, 1], [0, 2, 1, 0], ['a']*3+['b'], np.asarray(pairs))


def test_weighted_training_is_repeatable_loadable_and_uniform_default_is_unchanged(tmp_path):
    torch.set_num_threads(1)
    rng = np.random.RandomState(2)
    X = rng.randn(32, 4).astype(np.float32)
    data = X, np.tile(np.arange(4), 8), np.repeat(np.arange(8), 4)
    options = dict(epochs=3, batch_size=8, hidden=[8, 4], seed=3)
    default, _, hist = pp.train_model('pairwise', data, data, **options)
    explicit, _, hist2 = pp.train_model('pairwise', data, data, pair_weighting='uniform', **options)
    assert hist == hist2
    assert all(torch.equal(a, b) for a, b in zip(default.parameters(), explicit.parameters()))
    one, std, history = pp.train_model('pairwise', data, data, pair_weighting='ndcg', **options)
    two, _, again = pp.train_model('pairwise', data, data, pair_weighting='ndcg', **options)
    assert history == again
    assert all(torch.equal(a, b) for a, b in zip(one.parameters(), two.parameters()))
    pp.save_scorer(str(tmp_path/'model.pt'), one, std)
    np.testing.assert_array_equal(pp.load_scorer(str(tmp_path/'model.pt'))(X), pp.make_scorer(one, std)(X))
    np.testing.assert_array_equal(std.mean, X.mean(axis=0))
    with pytest.raises(ValueError):
        pp.train_model('pointwise', data, data, pair_weighting='ndcg', **options)
    with pytest.raises(ValueError):
        pp.train_model('pairwise', data, data, pair_weighting='invalid', **options)
