"""Catch wrong normalization, ignored channel weights, and invalid policies."""
from copy import deepcopy
import math

import pytest
from submission import fusion


def score(base, weights, **kwargs):
    fn = getattr(fusion, 'weighted_fusion_scores', None)
    assert callable(fn), 'weighted fusion has not been implemented'
    return fn(base, weights, **kwargs)


BASE = {'a': {'x': 0., 'y': 100.}, 'b': {'x': 5., 'y': 0.}, 'c': {'x': 10., 'y': 50.}}


def test_weighted_combsum_uses_each_channels_own_range_and_normalized_weights():
    assert score(BASE, {'x':3.,'y':1.}) == pytest.approx({'a':.25,'b':.375,'c':.875})


def test_weighted_rrf_uses_stable_one_based_ranks_and_its_constant():
    assert score(BASE, {'x':3.,'y':1.},method='rrf',c=0) == pytest.approx(
        {'a':.5,'b':11/24,'c':.875})


def test_weighted_mnz_counts_only_positive_normalized_active_channels():
    assert score(BASE, {'x':1.,'y':1.},method='combmnz') == pytest.approx({'a':.5,'b':.25,'c':1.5})
    assert score(BASE, {'x':1.,'y':0.},method='combmnz') == pytest.approx({'a':0.,'b':.5,'c':1.})


def test_inactive_channels_need_no_scores_and_inputs_are_not_mutated():
    base={'z':{'x':-10.},'a':{'x':-5.},'b':{'x':-5.}}
    original=deepcopy(base)
    assert score(base,{'x':1.,'absent':0.}) == {'z':0.,'a':1.,'b':1.}
    assert base==original
    assert score(base,{'x':1.},method='rrf',c=0)==pytest.approx({'z':1/3,'a':1.,'b':.5})


@pytest.mark.parametrize('weights',[{}, {'x':0.}, {'x':-1.}, {'x':math.nan}, {'x':math.inf}])
def test_invalid_weights_raise_instead_of_producing_invalid_rankings(weights):
    with pytest.raises(ValueError):
        score(BASE,weights)


@pytest.mark.parametrize('kwargs',[{'method':'unknown'},{'method':'rrf','c':-1},{'method':'rrf','c':math.inf}])
def test_invalid_method_or_rrf_constant_is_rejected(kwargs):
    with pytest.raises(ValueError):
        score(BASE,{'x':1.},**kwargs)


def test_empty_and_constant_channels_produce_finite_outputs_even_with_huge_weights():
    assert score({}, {'x':1.})=={}
    base={'a':{'x':7.,'y':-1.},'b':{'x':7.,'y':1.}}
    assert score(base,{'x':1e308,'y':1e308})==pytest.approx({'a':0.,'b':.5})
