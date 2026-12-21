"""Independent checks for optional query-batched neural training."""
import importlib
import math

import numpy as np
import pytest
import torch


def helper():
    return importlib.import_module('scripts.train_query_pairwise')


def test_top_pairs_cover_correct_preferences_without_duplicates():
    sample=helper().sample_top_pairs
    pairs=sample(np.array([3.,2.,1.]),np.array([0,2,1]),20,np.random.RandomState(0),top_k=1)
    assert set(map(tuple,pairs))=={(1,0),(2,0)}
    full=sample(np.array([3.,2.,1.]),np.array([0,2,1]),20,np.random.RandomState(0),top_k=2)
    assert set(map(tuple,full))=={(1,0),(2,0),(1,2)}
    assert full.dtype==np.int64 and full.shape==(3,2)
    empty=sample(np.array([1.,1.]),np.array([2,2]),5,np.random.RandomState(0),top_k=1)
    assert empty.shape==(0,2)


def test_top_pairs_are_capped_repeatable_and_only_touch_selected_top_rows():
    scores=np.arange(80,dtype=np.float32)
    labels=np.arange(80)%5
    one=helper().sample_top_pairs(scores,labels,23,np.random.RandomState(4),top_k=5)
    again=helper().sample_top_pairs(scores,labels,23,np.random.RandomState(4),top_k=5)
    np.testing.assert_array_equal(one,again)
    assert len(one)==23 and len(set(map(tuple,one)))==23
    assert np.all(labels[one[:,0]]>labels[one[:,1]])
    assert np.all(np.any(one>=75,axis=1))


@pytest.mark.parametrize('scores,labels,limit,top_k',[
    ([1],[0,1],4,1),([float('nan')],[1],4,1),([1],[5],4,1),
    ([1],[1],-1,1),([1],[1],1,0),([1],[1],1.5,1)])
def test_top_sampler_validates_inputs(scores,labels,limit,top_k):
    with pytest.raises(ValueError):
        helper().sample_top_pairs(np.asarray(scores),np.asarray(labels),limit,np.random.RandomState(0),top_k=top_k)


def test_query_loss_matches_hand_formula_and_detaches_rank_weights():
    scores=torch.tensor([2.,1.,0.],requires_grad=True)
    labels=np.array([0,2,1])
    uniform=np.array([[1,0],[2,0]])
    metric=np.array([[1,0],[2,0],[1,2]])
    loss=helper().query_pair_loss(scores,labels,uniform,metric,metric_weight=.5,k=1)
    a,b=math.log1p(math.exp(1)),math.log1p(math.exp(2))
    expected=.5*((a+b)/2)+.5*((a+b/3)/(1+1/3))
    assert loss.item()==pytest.approx(expected,abs=2e-7)
    loss.backward()
    assert scores.grad[0]>0 and scores.grad[1]<0 and scores.grad[2]<0
    assert scores.grad.sum().item()==pytest.approx(0,abs=1e-7)


def test_uniform_loss_and_zero_metric_mass_are_well_defined():
    scores=torch.zeros(4,requires_grad=True)
    labels=np.array([0,0,2,1])
    uniform=np.array([[2,0],[3,1]])
    tail=np.array([[2,3]])  # both below cutoff one -> zero delta weight
    plain=helper().query_pair_loss(scores,labels,uniform,tail,metric_weight=0.,k=1)
    assert plain.item()==pytest.approx(math.log(2))
    mixed=helper().query_pair_loss(scores,labels,uniform,tail,metric_weight=.5,k=1)
    assert mixed.item()==pytest.approx(.5*math.log(2))
    zero=helper().query_pair_loss(scores,labels,uniform,tail,metric_weight=1.,k=1)
    assert zero.item()==0
    zero.backward()
    assert torch.equal(scores.grad,torch.zeros(4))


def dataset(prefix,scale=1.):
    X=np.tile(np.array([[0.,2.],[1.,0.],[2.,1.]],dtype=np.float32),(10,1))*scale
    return X,np.tile([0,1,4],10),np.repeat([prefix+str(i) for i in range(10)],3)


def test_query_training_repeats_and_uses_only_train_statistics_and_staff_format(tmp_path):
    torch.set_num_threads(1)
    train,dev=dataset('t'),dataset('v',2)
    options=dict(seed=3,epochs=3,queries_per_batch=3,hidden=8,pairs_per_query=6,patience=3,metric_weight=.5,top_k=2)
    a,std,history=helper().train_query_model(train,dev,**options)
    b,_,again=helper().train_query_model(train,dev,**options)
    assert history==again and len(history)==3
    assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
    np.testing.assert_array_equal(std.mean,train[0].mean(axis=0))
    from harness.neural import load_scorer,make_scorer,save_scorer
    path=tmp_path/'model.pt';save_scorer(str(path),a,std)
    np.testing.assert_array_equal(load_scorer(str(path))(dev[0]),make_scorer(a,std)(dev[0]))
    assert all(item['queries_with_gradient']==10 for item in history)
    assert all(0<=item['metric_active_pair_fraction']<=1 for item in history)


def test_query_training_rejects_overlapping_queries_or_invalid_options():
    train=dataset('t');dev=dataset('v')
    with pytest.raises(ValueError,match='disjoint'):
        helper().train_query_model(train,train)
    for options in [{'metric_weight':1.1},{'top_fraction':0.},{'queries_per_batch':0},{'pairs_per_query':1}]:
        with pytest.raises(ValueError):helper().train_query_model(train,dev,**options)


def test_fixed_epoch_fit_needs_no_validation_and_returns_final_trained_state(tmp_path):
    torch.set_num_threads(1)
    train=dataset('t')
    opts=dict(seed=3,queries_per_batch=3,hidden=8,pairs_per_query=6,patience=1,
              metric_weight=.5,top_k=2,fixed_epochs=True)
    one,_,first=helper().train_query_model(train,None,epochs=1,**opts)
    net,std,history=helper().train_query_model(train,None,epochs=5,**opts)
    again,_,repeated=helper().train_query_model(train,None,epochs=5,**opts)
    assert len(history)==5 and history[0]==first[0] and history==repeated
    assert all('dev_ndcg@10' not in row for row in history)
    assert history[-1]['train_loss']<history[0]['train_loss']
    assert any(not torch.equal(x,y) for x,y in zip(one.parameters(),net.parameters()))
    assert all(torch.equal(x,y) for x,y in zip(again.parameters(),net.parameters()))
    from harness.neural import load_scorer,make_scorer,save_scorer
    first_scores=make_scorer(one,std)(train[0])[:3]
    scores=make_scorer(net,std)(train[0])[:3]
    assert scores[2]-scores[0]>first_scores[2]-first_scores[0]
    path=tmp_path/'fixed.pt';save_scorer(str(path),net,std)
    np.testing.assert_array_equal(load_scorer(str(path))(train[0]),make_scorer(net,std)(train[0]))


def test_fixed_epoch_mode_rejects_ambiguous_validation_roles():
    train=dataset('t');dev=dataset('v')
    with pytest.raises(ValueError,match='validation'):
        helper().train_query_model(train,None,epochs=1)
    with pytest.raises(ValueError,match='validation'):
        helper().train_query_model(train,dev,epochs=1,fixed_epochs=True)
    with pytest.raises(ValueError,match='boolean'):
        helper().train_query_model(train,None,epochs=1,fixed_epochs='yes')


def test_warm_continuation_preserves_affine_map_and_frozen_layers_without_mutating_parent():
    from harness.neural import ScoringNetwork,make_scorer
    from harness.preprocessing import Standardizer
    from scripts.train_bounded_pairwise import embed_clipped_head
    torch.set_num_threads(1);torch.manual_seed(7)
    raw=Standardizer(np.array([1.,2.]),np.array([2.,3.]))
    head_std=Standardizer(np.zeros(2),np.ones(2))
    initial,std=embed_clipped_head(ScoringNetwork(2,8),raw,head_std)
    saved={k:v.clone() for k,v in initial.state_dict().items()}
    train=dataset('t')
    before=make_scorer(initial,std)(train[0])[:3]
    net,used,history=helper().train_query_model(train,None,seed=2,epochs=5,
        queries_per_batch=2,pairs_per_query=6,lr=.01,metric_weight=0.,top_k=2,
        fixed_epochs=True,initial_scorer=(initial,std))
    after=make_scorer(net,used)(train[0])[:3]
    assert after[2]-after[0]>before[2]-before[0]
    assert all(torch.equal(saved[k],v) for k,v in initial.state_dict().items())
    for i in [0,2]:
        for name in ['weight','bias']:
            assert torch.equal(getattr(net.net[i],name),getattr(initial.net[i],name))
            assert not getattr(net.net[i],name).requires_grad
    assert any(not torch.equal(v,saved[k]) for k,v in net.state_dict().items())
    np.testing.assert_array_equal(used.mean,raw.mean)
    np.testing.assert_array_equal(used.std,raw.std)
    assert len(history)==5


def test_warm_zero_rate_is_the_exact_parent_even_on_shifted_fitting_data():
    from harness.neural import ScoringNetwork,make_scorer
    from harness.preprocessing import Standardizer
    torch.set_num_threads(1);torch.manual_seed(4)
    net=ScoringNetwork(2,8);std=Standardizer(np.array([100.,-100.]),np.array([20.,30.]))
    train=dataset('t',3.)
    fitted,used,_=helper().train_query_model(train,None,epochs=2,lr=0.,hidden=4,
        queries_per_batch=3,pairs_per_query=6,top_k=2,fixed_epochs=True,initial_scorer=(net,std))
    np.testing.assert_array_equal(make_scorer(fitted,used)(train[0]),make_scorer(net,std)(train[0]))
    assert used is not std and fitted is not net


def test_warm_continuation_rejects_incompatible_or_nonfinite_parents():
    from harness.neural import ScoringNetwork
    from harness.preprocessing import Standardizer
    train=dataset('t');good=Standardizer(np.zeros(2),np.ones(2))
    with pytest.raises(ValueError,match='fixed'):
        helper().train_query_model(train,dataset('v'),initial_scorer=(ScoringNetwork(2,4),good))
    for model,std in [(ScoringNetwork(3,4),good),
                      (ScoringNetwork(2,4),Standardizer(np.zeros(2),np.zeros(2)))]:
        with pytest.raises(ValueError):
            helper().train_query_model(train,None,fixed_epochs=True,initial_scorer=(model,std))
    model=ScoringNetwork(2,4)
    with torch.no_grad():model.net[0].weight[0,0]=float('nan')
    with pytest.raises(ValueError):
        helper().train_query_model(train,None,fixed_epochs=True,initial_scorer=(model,good))
