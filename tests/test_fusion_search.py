"""Vectorized search must match independent, hand-checked staff metrics."""
import importlib
import importlib.util

import numpy as np
import pytest


def search():
    assert importlib.util.find_spec('scripts.fusion_search'), 'fusion search is missing'
    return importlib.import_module('scripts.fusion_search')


def test_grid_contains_nonnegative_unit_sum_policies_without_duplicates():
    grid=search().candidate_grid(units=2)
    assert len(grid)==51  # 10 simplex weights * (CombSUM + four RRF constants) + CombMNZ
    signatures=set()
    for item in grid:
        assert sum(item['weights'].values())==pytest.approx(1.)
        assert min(item['weights'].values())>=0
        signature=(item['method'],item.get('c'),tuple(item['weights'].items()))
        assert signature not in signatures;signatures.add(signature)


def test_top_ten_metrics_include_zero_relevance_queries_and_use_true_ap_denominator():
    module=search()
    # First query: the relevant doc is third; second query: no relevance.
    channels=np.array([[0,2,0,0],[1,1,0,0],[2,0,0,0],[1,1,1,1],[1,1,1,1]],dtype=float)
    labels=np.array([0,0,1,0,0]);qids=np.array(['a','a','a','b','b'])
    a={'id':'x','method':'combsum','weights':{'bm25_whole_document':1.}}
    b={'id':'y','method':'combsum','weights':{'bm25_title':1.}}
    result=module.evaluate_grid(channels,labels,qids,[a,b],folds=2,seed=0)
    np.testing.assert_allclose(result['ndcg'],[[1.,.5],[0.,0.]],atol=1e-14)
    np.testing.assert_allclose(result['map'],[[1.,1/3],[0.,0.]],atol=1e-14)
    assert result['selection']['selected_policy']['id']=='x'


def test_ap_does_not_normalize_by_only_the_top_ten_relevant_documents():
    module=search();channels=np.ones((12,4));labels=np.ones(12,dtype=int)
    scores,ap=module.score_query(channels,labels,[{'id':'x','method':'combsum','weights':{'bm25_whole_document':1.}}])
    assert scores[0]==pytest.approx(1.) and ap[0]==pytest.approx(10/12)


def test_outer_fold_selection_does_not_use_its_own_validation_labels():
    module=search()
    candidates=[{'id':'a'},{'id':'b'}]
    ndcg=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    result=module.select_policies(ndcg,ndcg,candidates,np.array([0,0,1,1]))
    choices=result['nested_selection']['folds']
    assert choices[0]['selected_id']=='b' and choices[0]['validation']['ndcg@10']==0.
    assert choices[1]['selected_id']=='a' and choices[1]['validation']['ndcg@10']==0.


def test_vectorized_weighted_rrf_matches_hand_checked_order_with_ties():
    module=search()
    X=np.array([[0.,100.,0.,0.],[5.,0.,0.,0.],[10.,50.,0.,0.]])
    policy={'id':'rrf','method':'rrf','c':0.,'weights':{'bm25_whole_document':3.,'bm25_title':1.}}
    ndcg,ap=module.score_query(X,np.array([0,1,2]),[policy])
    # Order c,a,b; ideal c,b,a.
    ideal=3.+1./np.log2(3.)
    assert ndcg[0]==pytest.approx((3.+1./2.)/ideal)
    assert ap[0]==pytest.approx((1.+2/3)/2)


def test_perfect_rankings_do_not_exceed_one_from_floating_point_summation():
    labels=np.array([4,3,2,2,2,1,1,0])
    X=np.repeat((-np.arange(8,dtype=float))[:,None],4,axis=1)
    policy={'id':'perfect','method':'combsum','weights':{'bm25_whole_document':1.}}
    ndcg,ap=search().score_query(X,labels,[policy])
    assert 0<=ndcg[0]<=1 and ndcg[0]==pytest.approx(1.)
