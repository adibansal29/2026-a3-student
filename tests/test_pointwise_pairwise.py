"""Neural loss, sampling, optimization, and training contracts on synthetic data."""
from collections import Counter
import math
import random

import numpy as np
import pytest
import torch
from torch import nn

from submission import pointwise_pairwise as pp


def _dataset(queries=4):
    labels = np.tile(np.arange(4), queries)
    features = np.column_stack([labels, np.full(len(labels), 7.0)]).astype(np.float32)
    qids = np.repeat(np.arange(queries), 4)
    return features, labels, qids


def test_seed_restarts_all_three_random_generators():
    pp.set_seed(17)
    first = (random.random(), np.random.random(3), torch.rand(3))
    pp.set_seed(17)
    second = (random.random(), np.random.random(3), torch.rand(3))
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    assert torch.equal(first[2], second[2])
    pp.set_seed(18)
    assert random.random() != first[0]


def test_pointwise_loss_is_mean_squared_error_with_correct_gradient():
    scores = torch.tensor([1.0, 2.0], requires_grad=True)
    loss = pp.pointwise_loss(scores, torch.tensor([0.0, 2.0]))
    assert loss.item() == pytest.approx(0.5)
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([1.0, 0.0]))


def test_ranknet_is_unweighted_mean_logistic_loss_with_correct_gradient():
    preferred = torch.tensor([2.0, 0.0], dtype=torch.float64, requires_grad=True)
    other = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    loss = pp.ranknet_loss(preferred, other)
    assert loss.item() == pytest.approx(0.4100375958)
    loss.backward()
    torch.testing.assert_close(preferred.grad, torch.tensor([-0.0596014610, -0.25], dtype=torch.float64))
    torch.testing.assert_close(other.grad, -preferred.grad)


def test_ranknet_extreme_margins_have_finite_loss_and_gradients():
    preferred = torch.tensor([-1000.0, 1000.0], requires_grad=True)
    other = torch.tensor([1000.0, -1000.0], requires_grad=True)
    loss = pp.ranknet_loss(preferred, other)
    assert loss.item() == pytest.approx(1000.0)
    loss.backward()
    torch.testing.assert_close(preferred.grad, torch.tensor([-0.5, 0.0]))
    torch.testing.assert_close(other.grad, torch.tensor([0.5, 0.0]))


@pytest.mark.parametrize("loss", [pp.pointwise_loss, pp.ranknet_loss])
@pytest.mark.parametrize("left, right", [([], []), ([1.0, 2.0], [1.0]), ([[1.0]], [1.0])])
def test_losses_reject_empty_or_broadcasting_inputs(loss, left, right):
    with pytest.raises(ValueError):
        loss(torch.tensor(left), torch.tensor(right))


def test_pairs_are_complete_and_oriented_for_interleaved_queries():
    qids = ["a", "b", "a", "b", "a", "b", "c"]
    labels = [2, 0, 0, 1, 1, 1, 4]
    pairs = pp.make_pairs(qids, labels, 100, np.random.RandomState(0))
    assert pairs.shape == (5, 2)
    assert np.issubdtype(pairs.dtype, np.integer)
    assert set(map(tuple, pairs)) == {(0, 2), (0, 4), (4, 2), (3, 1), (5, 1)}


def test_pairs_support_hashable_tuple_query_ids():
    pairs = pp.make_pairs([(1, "a"), (2, "b"), (1, "a"), (2, "b")], [1, 0, 0, 1], 10, np.random.RandomState(1))
    assert set(map(tuple, pairs)) == {(0, 2), (3, 1)}


@pytest.mark.parametrize("qids, labels, cap", [
    ([], [], 10), (["a"], [1], 10), (["a", "a"], [1, 1], 10), (["a", "a"], [2, 0], 0),
])
def test_pairs_without_preferences_have_empty_two_column_integer_output(qids, labels, cap):
    pairs = pp.make_pairs(qids, labels, cap, np.random.RandomState(0))
    assert pairs.shape == (0, 2)
    assert np.issubdtype(pairs.dtype, np.integer)


def test_pair_sampling_is_capped_unique_and_uses_only_the_supplied_rng():
    qids = np.tile(np.arange(5), 20)
    labels = np.repeat(np.arange(20) % 5, 5)
    np.random.seed(0)
    first = pp.make_pairs(qids, labels, 17, np.random.RandomState(4))
    np.random.seed(999)
    second = pp.make_pairs(qids, labels, 17, np.random.RandomState(4))
    np.testing.assert_array_equal(first, second)
    assert len(first) == 85 and len(set(map(tuple, first))) == 85
    assert np.all(qids[first[:, 0]] == qids[first[:, 1]])
    assert np.all(labels[first[:, 0]] > labels[first[:, 1]])
    assert Counter(qids[first[:, 0]]) == {q: 17 for q in range(5)}
    assert not np.array_equal(first, pp.make_pairs(qids, labels, 17, np.random.RandomState(5)))


def test_pair_sampling_matches_independent_enumeration_on_small_cases():
    rng = np.random.RandomState(12)
    for _ in range(12):
        qids, labels = rng.randint(0, 4, 21), rng.randint(0, 5, 21)
        valid = {(i, j) for i in range(21) for j in range(21) if qids[i] == qids[j] and labels[i] > labels[j]}
        totals = Counter(qids[i] for i, _ in valid)
        for cap in [0, 1, 4, 1000]:
            pairs = pp.make_pairs(qids, labels, cap, rng)
            selected = set(map(tuple, pairs))
            assert len(selected) == len(pairs)
            assert selected <= valid
            assert Counter(qids[i] for i, _ in selected) == Counter({q: min(n, cap) for q, n in totals.items()})


@pytest.mark.parametrize("qids, labels, cap", [
    (["a"], [1, 0], 1), (["a"], [[1]], 1), (["a"], [math.nan], 1), (["a"], [1], -1),
])
def test_pair_sampling_rejects_invalid_inputs(qids, labels, cap):
    with pytest.raises(ValueError):
        pp.make_pairs(qids, labels, cap, np.random.RandomState(0))


def test_pointwise_step_updates_parameters_and_clears_previous_gradients():
    network = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Flatten(0))
    nn.init.zeros_(network[0].weight)
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    x, y = torch.tensor([[1.0], [2.0]]), torch.tensor([1.0, 2.0])
    assert pp.pointwise_step(network, optimizer, x, y) == pytest.approx(2.5)
    assert network[0].weight.item() == pytest.approx(0.5)
    network[0].weight.grad.fill_(123.0)
    assert pp.pointwise_step(network, optimizer, x, y) == pytest.approx(0.625)
    assert network[0].weight.item() == pytest.approx(0.75)


def test_pairwise_step_uses_shared_weights_and_clears_previous_gradients():
    network = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Flatten(0))
    nn.init.zeros_(network[0].weight)
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    preferred, other = torch.tensor([[2.0]]), torch.tensor([[0.0]])
    assert pp.pairwise_step(network, optimizer, preferred, other) == pytest.approx(math.log(2))
    assert network[0].weight.item() == pytest.approx(0.1)
    network[0].weight.grad.fill_(123.0)
    assert pp.pairwise_step(network, optimizer, preferred, other) == pytest.approx(0.5981388694)
    assert network[0].weight.item() == pytest.approx(0.1900332005)


@pytest.mark.parametrize("kind", ["pointwise", "pairwise"])
def test_training_learns_simple_ranking_and_roundtrips_with_staff_loader(kind, tmp_path):
    train = _dataset()
    network, standardizer, history = pp.train_model(
        kind, train, train, seed=3, epochs=20, batch_size=16, lr=0.03,
        pairs_per_query=20, patience=20, hidden=8,
    )
    assert len(history) == 20
    assert [row["epoch"] for row in history] == list(range(1, 21))
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert all(math.isfinite(row["train_loss"]) for row in history)
    scorer = pp.make_scorer(network, standardizer)
    assert pp.dev_ndcg(scorer, *train) == pytest.approx(1.0)
    assert pp.dev_ndcg(scorer, *train) == pytest.approx(max(row["dev_ndcg@10"] for row in history))
    assert not network.training
    path = tmp_path / f"{kind}.pt"
    pp.save_scorer(str(path), network, standardizer)
    np.testing.assert_array_equal(pp.load_scorer(str(path))(train[0]), scorer(train[0]))


@pytest.mark.parametrize("kind", ["pointwise", "pairwise"])
def test_training_repeats_identical_weights_and_history_given_seed(kind):
    data = _dataset()
    one, std_one, hist_one = pp.train_model(kind, data, data, seed=17, epochs=3, batch_size=5, hidden=[8, 4])
    two, std_two, hist_two = pp.train_model(kind, data, data, seed=17, epochs=3, batch_size=5, hidden=[8, 4])
    assert hist_one == hist_two
    for first, second in zip(one.parameters(), two.parameters()):
        assert torch.equal(first, second)
    np.testing.assert_array_equal(std_one.mean, std_two.mean)
    np.testing.assert_array_equal(std_one.std, std_two.std)


@pytest.mark.parametrize("kind", ["pointwise", "pairwise"])
def test_early_stopping_counts_ties_and_restores_a_deep_copy_of_best_weights(kind):
    train = _dataset()
    dev = (train[0] + 100.0, np.zeros_like(train[1]), train[2])
    first, _, _ = pp.train_model(kind, train, dev, seed=4, epochs=1, batch_size=5, hidden=8)
    best, std, history = pp.train_model(kind, train, dev, seed=4, epochs=10, batch_size=5, patience=2, hidden=8)
    assert len(history) == 3 and [row["dev_ndcg@10"] for row in history] == [0.0, 0.0, 0.0]
    for first_epoch, restored in zip(first.parameters(), best.parameters()):
        assert torch.equal(first_epoch, restored)
    np.testing.assert_allclose(std.mean, train[0].mean(axis=0))
    assert std.std[1] == 1.0


@pytest.mark.parametrize("kind", ["pointwise", "pairwise"])
def test_epoch_loss_weights_partial_batches_by_example_count(kind):
    data = _dataset(queries=1)
    network, std, history = pp.train_model(
        kind, data, data, seed=0, epochs=1, batch_size=4 if kind == "pairwise" else 3,
        lr=0.0, pairs_per_query=100, hidden=8,
    )
    scores = pp.make_scorer(network, std)(data[0]).astype(np.float64)
    if kind == "pointwise":
        expected = np.mean((scores - data[1]) ** 2)
    else:
        margins = [scores[i] - scores[j] for i in range(4) for j in range(i)]
        expected = np.mean(np.logaddexp(0, -np.asarray(margins)))
    assert history[0]["train_loss"] == pytest.approx(expected, rel=1e-6)


def test_pairwise_training_without_preferences_raises_instead_of_saving_untrained_model():
    features, labels, qids = _dataset()
    data = features, np.zeros_like(labels), qids
    with pytest.raises(ValueError, match="pair"):
        pp.train_model("pairwise", data, data, epochs=1)


@pytest.mark.parametrize("options", [
    {"kind": "unknown"}, {"epochs": 0}, {"batch_size": 0}, {"patience": 0},
    {"lr": -1.0}, {"lr": math.nan}, {"pairs_per_query": 0},
])
def test_training_rejects_invalid_configuration(options):
    data = _dataset()
    config = {"kind": "pairwise", "epochs": 1, **options}
    with pytest.raises(ValueError):
        pp.train_model(train=data, dev=data, **config)


@pytest.mark.parametrize("problem", ["empty", "dimensions", "labels", "qids", "nonfinite"])
def test_training_rejects_invalid_datasets(problem):
    train = _dataset()
    if problem == "empty":
        bad = tuple(x[:0] for x in train)
    elif problem == "dimensions":
        bad = (train[0][:, :1], train[1], train[2])
    elif problem == "labels":
        bad = (train[0], train[1][:-1], train[2])
    elif problem == "qids":
        bad = (train[0], train[1], train[2][:-1])
    else:
        features = train[0].copy()
        features[0, 0] = np.nan
        bad = features, train[1], train[2]
    with pytest.raises(ValueError):
        pp.train_model("pointwise", train, bad, epochs=1)
