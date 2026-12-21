"""Fusion mathematics and candidate-pool behavior, independent of toy labels."""
from copy import deepcopy
import math

import pytest

from submission.fusion import combmnz_scores, combsum_scores, minmax_normalize, rrf_scores
from submission.ranking import fuse_candidates


METHODS = [rrf_scores, combsum_scores, combmnz_scores]
CHANNELS = (
    "bm25_whole_document", "bm25_title",
    "lmir_dir_whole_document", "lmir_jm_whole_document",
)


def test_rrf_worked_example_all_documents():
    base = {
        "a": {"x": 3.0, "y": 1.0},
        "b": {"x": 2.0, "y": 3.0},
        "c": {"x": 1.0, "y": 2.0},
    }
    assert rrf_scores(base) == pytest.approx({
        "a": 1 / 61 + 1 / 63,
        "b": 1 / 62 + 1 / 61,
        "c": 1 / 63 + 1 / 62,
    })


@pytest.mark.parametrize("method, expected", [
    (combsum_scores, {"a": 0.0, "b": 1.5, "c": 1.5}),
    (combmnz_scores, {"a": 0.0, "b": 3.0, "c": 3.0}),
])
def test_score_fusion_worked_example(method, expected):
    base = {
        "a": {"x": 1.0, "y": 10.0},
        "b": {"x": 3.0, "y": 20.0},
        "c": {"x": 2.0, "y": 30.0},
    }
    assert method(base) == pytest.approx(expected)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("channels", [None, ("x",)])
def test_empty_pool_returns_empty_scores(method, channels):
    assert method({}, channels=channels) == {}


@pytest.mark.parametrize("method", METHODS)
def test_explicitly_empty_channel_selection_contributes_nothing(method):
    assert method({"a": {"x": 1.0}, "b": {"x": 2.0}}, channels=iter(())) == {
        "a": 0.0, "b": 0.0,
    }


@pytest.mark.parametrize("method, kwargs, expected", [
    (rrf_scores, {"c": 0.0}, {"a": 1.0, "b": 0.5, "c": 1 / 3}),
    (combsum_scores, {}, {"a": 1.0, "b": 0.5, "c": 0.0}),
    (combmnz_scores, {}, {"a": 1.0, "b": 0.5, "c": 0.0}),
])
def test_channel_generator_selects_only_requested_channel(method, kwargs, expected):
    base = {
        "a": {"x": 0.0, "y": -1.0},
        "b": {"x": 10.0, "y": -2.0},
        "c": {"x": 1000.0, "y": -3.0},
    }
    assert method(base, channels=(ch for ch in ["y"]), **kwargs) == pytest.approx(expected)


def test_rrf_tied_channel_uses_insertion_order_and_distinct_one_based_ranks():
    assert rrf_scores({"z": {"x": 7.0}, "a": {"x": 7.0}, "m": {"x": 7.0}}) == {
        "z": 1 / 61, "a": 1 / 62, "m": 1 / 63,
    }


def test_rrf_ranks_negative_lmir_scores_higher_first():
    assert rrf_scores({"a": {"lm": -30.0}, "b": {"lm": -10.0}, "c": {"lm": -20.0}}, c=0) == {
        "a": 1 / 3, "b": 1.0, "c": 0.5,
    }


@pytest.mark.parametrize("c", [-1.0, -0.5, math.inf, -math.inf, math.nan])
def test_rrf_rejects_invalid_smoothing_constant(c):
    with pytest.raises(ValueError):
        rrf_scores({"a": {"x": 1.0}}, c=c)


@pytest.mark.parametrize("values, expected", [
    ({}, {}),
    ({"a": 7.0}, {"a": 0.0}),
    ({"a": -5.0, "b": -5.0}, {"a": 0.0, "b": 0.0}),
    ({"a": -30.0, "b": -10.0, "c": -20.0}, {"a": 0.0, "b": 1.0, "c": 0.5}),
    ({"a": -1e308, "b": 0.0, "c": 1e308}, {"a": 0.0, "b": 0.5, "c": 1.0}),
])
def test_minmax_normalization_handles_empty_constant_negative_and_large_values(values, expected):
    assert minmax_normalize(values) == pytest.approx(expected)


@pytest.mark.parametrize("method, expected", [
    (combsum_scores, {"a": 1.0, "b": 1.5, "c": 2.0}),
    (combmnz_scores, {"a": 1.0, "b": 3.0, "c": 4.0}),
])
def test_score_fusion_ignores_constant_channels_and_mnz_counts_only_positive_scores(method, expected):
    base = {
        "a": {"x": 10.0, "y": 1.0, "z": 4.0, "constant": 7.0},
        "b": {"x": 20.0, "y": 1.0, "z": 4.0, "constant": 7.0},
        "c": {"x": 30.0, "y": 3.0, "z": 2.0, "constant": 7.0},
    }
    assert method(base) == pytest.approx(expected)


@pytest.mark.parametrize("method, expected", [
    (rrf_scores, {"a": 2 / 61}),
    (combsum_scores, {"a": 0.0}),
    (combmnz_scores, {"a": 0.0}),
])
def test_single_candidate_has_two_rank_contributions_but_no_normalized_signal(method, expected):
    assert method({"a": {"x": -1.0, "y": 99.0}}) == pytest.approx(expected)


@pytest.mark.parametrize("method", METHODS)
def test_fusion_is_repeatable_preserves_document_order_and_does_not_mutate_input(method):
    base = {"z": {"x": 3.0, "y": -9.0}, "a": {"x": 1.0, "y": -3.0}}
    original = deepcopy(base)
    first = method(base)
    assert list(first) == ["z", "a"]
    assert first == method(base)
    assert base == original


@pytest.mark.parametrize("method", METHODS)
def test_missing_requested_channel_is_not_silently_ignored(method):
    with pytest.raises(KeyError):
        method({"a": {"x": 1.0}}, channels=["missing"])


def test_competition_entry_uses_train_selected_weights_and_query_local_ranges():
    base = {
        "a": dict(zip(CHANNELS, [0.0, 100.0, 0.0, 1000.0])),
        "b": dict(zip(CHANNELS, [5.0, 0.0, 10.0, -1000.0])),
        "c": dict(zip(CHANNELS, [10.0, 50.0, 5.0, 0.0])),
    }
    result = fuse_candidates("query", ["a", "b", "c"], base, 3)
    assert [doc for doc, _ in result] == ["c", "b", "a"]
    assert [value for _,value in result] == pytest.approx([.6875,.5625,.25])


def test_competition_entry_uses_candidate_order_deduplicates_and_excludes_foreign_scores():
    base = {
        "foreign": dict.fromkeys(CHANNELS, 1000.0),
        "a": dict(zip(CHANNELS, [1.0,2.0,1.0,9.0])),
        "m": dict.fromkeys(CHANNELS, 0.0),
        "z": dict(zip(CHANNELS, [2.0,1.0,2.0,1.0])),
    }
    ids = ["z", "a", "z", "m"]
    original = deepcopy(base)
    result = fuse_candidates("query", ids, base, 10)
    assert [doc for doc, _ in result] == ["z", "a", "m"]
    assert [score for _, score in result] == pytest.approx([.875,.625,0.])
    assert base == original and ids == ["z", "a", "z", "m"]


def test_competition_entry_keeps_candidate_order_for_equal_fused_scores():
    base = {
        "a": dict(zip(CHANNELS, [0.0, 1.0, 1.0, 10.0])),
        "z": dict(zip(CHANNELS, [1.0, 1.0, 0.0, 0.0])),
    }
    result = fuse_candidates("query", ["z", "a"], base, 2)
    assert result[0][1] == result[1][1]
    assert result[0][1] == pytest.approx(.375)
    assert [doc for doc, _ in result] == ["z", "a"]


@pytest.mark.parametrize("k, expected", [(-1, []), (0, []), (1, ["z"]), (10, ["z", "a", "m"])])
def test_competition_entry_respects_result_limit(k, expected):
    base = {doc: dict.fromkeys(CHANNELS, 1.0) for doc in ["z", "a", "m"]}
    assert [doc for doc, _ in fuse_candidates("query", list(base), base, k)] == expected


def test_competition_entry_handles_empty_candidate_pool():
    assert fuse_candidates("query", [], {}, 10) == []
