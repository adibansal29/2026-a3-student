"""Hand-checked score-distribution normalization; graded fusion stays intact."""
import numpy as np
import pytest


@pytest.mark.parametrize('method,expected',[
    ('zscore',[-.5,-.5,-.5,1.5]),
    ('dbsf2',[.375,.375,.375,.875]),
    ('dbsf3',[5/12,5/12,5/12,.75])])
def test_sample_standard_deviation_and_sigma_endpoints_match_hand_values(method,expected):
    from submission.distribution_fusion import normalize_score_distribution
    np.testing.assert_allclose(normalize_score_distribution([0,0,0,4],method),expected,rtol=0,atol=1e-15)


def test_iqr_is_robust_to_a_large_outlier_and_has_defined_sparse_fallback():
    from submission.distribution_fusion import normalize_score_distribution
    np.testing.assert_allclose(normalize_score_distribution([0,1,2,3,100],'iqr'),[1/3,5/12,.5,7/12,1.],atol=1e-15)
    np.testing.assert_allclose(normalize_score_distribution([0,0,0,0,4],'iqr'),[.5,.5,.5,.5,2/3],atol=1e-15)


@pytest.mark.parametrize('method',['zscore','dbsf2','dbsf3','iqr'])
def test_distributions_are_positive_affine_invariant_constant_safe_and_finite_at_extreme_scales(method):
    from submission.distribution_fusion import normalize_score_distribution
    x=np.array([-2.,-1.,0.,4.]);before=x.copy()
    np.testing.assert_allclose(normalize_score_distribution(x,method),normalize_score_distribution(3*x+10,method),atol=2e-15)
    np.testing.assert_allclose(normalize_score_distribution(x*1e300,method),normalize_score_distribution(x,method),atol=2e-15)
    np.testing.assert_array_equal(normalize_score_distribution([5,5,5],method),np.zeros(3))
    np.testing.assert_array_equal(x,before)
    assert normalize_score_distribution([],method).shape==(0,)


def test_weighted_fusion_uses_all_candidates_and_preserves_ids_without_mutation():
    from submission.distribution_fusion import distribution_scores
    values={'x':{'a':0.,'b':2.},'y':{'a':1.,'b':0.},'z':{'a':2.,'b':1.}}
    before={k:dict(v) for k,v in values.items()}
    scores=distribution_scores(values,{'a':.75,'b':.25},'zscore')
    assert list(scores)==['x','y','z']
    assert scores==pytest.approx({'x':-.5,'y':-.25,'z':.75})
    assert values==before


@pytest.mark.parametrize('values,method',[([float('nan')],'zscore'),([float('inf')],'dbsf3'),([[1]],'zscore'),([1],'unknown')])
def test_invalid_normalization_is_rejected(values,method):
    from submission.distribution_fusion import normalize_score_distribution
    with pytest.raises(ValueError):normalize_score_distribution(values,method)


@pytest.mark.parametrize('weights',[{}, {'a':0.}, {'a':-1.}, {'a':float('nan')}])
def test_invalid_fusion_weights_are_rejected(weights):
    from submission.distribution_fusion import distribution_scores
    with pytest.raises(ValueError):distribution_scores({'x':{'a':1.}},weights,'zscore')
