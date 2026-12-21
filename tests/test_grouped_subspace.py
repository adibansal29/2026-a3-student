"""Catch view misalignment and unequal original-feature exposure."""
import numpy as np
import pytest
import scripts.grouped_subspace as group


def test_each_original_feature_is_omitted_once_across_parents():
    masks=group.balanced_feature_subspaces(7,3,parents=3,seed=41)
    seen=np.zeros(7,dtype=int)
    for mask in masks:
        raw=mask[mask<7]
        seen[raw]+=1
        assert 0<len(raw)<7
    np.testing.assert_array_equal(seen,[2,2,2,2,2,2,2])


def test_all_views_of_an_original_feature_stay_together_in_column_order():
    for mask in group.balanced_feature_subspaces(5,4,parents=3,seed=9):
        blocks=[mask[(mask>=5*b)&(mask<5*(b+1))]-5*b for b in range(4)]
        for view in blocks[1:]:np.testing.assert_array_equal(view,blocks[0])
        assert np.issubdtype(mask.dtype,np.integer)
        assert len(set(mask))==len(mask)
        assert np.all(np.diff(mask)>0)


def test_local_seed_is_reproducible_without_changing_global_rng():
    np.random.seed(127);before=np.random.get_state()
    a=group.balanced_feature_subspaces(11,2,parents=4,seed=29)
    b=group.balanced_feature_subspaces(11,2,parents=4,seed=29)
    after=np.random.get_state()
    for left,right in zip(a,b):np.testing.assert_array_equal(left,right)
    assert before[0]==after[0] and before[2:]==after[2:]
    np.testing.assert_array_equal(before[1],after[1])


@pytest.mark.parametrize('width,views,parents',[(0,3,3),(2,3,3),(7,0,3),(7,3,1),(7.5,3,3)])
def test_invalid_group_shapes_fail_before_fitting(width,views,parents):
    with pytest.raises(ValueError):group.balanced_feature_subspaces(width,views,parents=parents,seed=0)
