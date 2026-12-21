"""Clipping must be expressible by the actual pristine staff MLP."""
import importlib
import numpy as np
import pytest
import torch
from harness.neural import ScoringNetwork,load_scorer,make_scorer,save_scorer
from harness.preprocessing import Standardizer


def helper():return importlib.import_module('scripts.train_bounded_pairwise')


def test_fixed_relu_layers_match_clipped_head_even_far_outside_training_range(tmp_path):
    torch.manual_seed(7)
    head=ScoringNetwork(3,8)
    raw=Standardizer(np.array([2.,-1.,0.]),np.array([1.,2.,.5]))
    clipped=Standardizer(np.array([.2,-.3,.1]),np.array([.8,1.3,.9]))
    net,std=helper().embed_clipped_head(head,raw,clipped,clip=5.)
    X=np.array([[-1000,2000,0],[1000,-1000,-1000],[2,-1,0],[7,9,2.5],[-3,-11,-2.5]],dtype=np.float32)
    expected=make_scorer(head,clipped)(np.clip(raw.transform(X),-5,5))
    actual=make_scorer(net,std)(X)
    np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=3e-6)
    assert net.hidden_sizes==[3,3,8]
    path=tmp_path/'bounded.pt';save_scorer(str(path),net,std)
    np.testing.assert_array_equal(load_scorer(str(path))(X),actual)
    blob=torch.load(path,weights_only=True)
    assert set(blob)=={'config','state_dict','standardizer'}
    assert all(not p.requires_grad for layer in [net.net[0],net.net[2]] for p in layer.parameters())


@pytest.mark.parametrize('clip',[0,-1,float('nan'),float('inf')])
def test_embedding_rejects_invalid_clip(clip):
    std=Standardizer(np.zeros(2),np.ones(2))
    with pytest.raises(ValueError):helper().embed_clipped_head(ScoringNetwork(2,4),std,std,clip=clip)


def test_embedding_rejects_invalid_scalers_or_network_shape():
    std=Standardizer(np.zeros(2),np.ones(2))
    with pytest.raises(ValueError):helper().embed_clipped_head(ScoringNetwork(2,[4,4]),std,std)
    with pytest.raises(ValueError):helper().embed_clipped_head(ScoringNetwork(257,4),Standardizer(np.zeros(257),np.ones(257)),Standardizer(np.zeros(257),np.ones(257)))
    with pytest.raises(ValueError):helper().embed_clipped_head(ScoringNetwork(2,4),std,Standardizer(np.zeros(2),np.array([1.,0.])))


def test_bounded_training_preserves_train_statistics_and_repeats(tmp_path):
    torch.set_num_threads(1)
    X=np.tile(np.array([[0.,2.],[1.,0.],[100.,1.]],dtype=np.float32),(8,1))
    y=np.tile([0,1,4],8)
    train=(X,y,np.repeat(['t'+str(i) for i in range(8)],3))
    dev=(X*2,y,np.repeat(['v'+str(i) for i in range(8)],3))
    opts=dict(seed=4,epochs=2,patience=2,hidden=8,queries_per_batch=4,pairs_per_query=6,top_k=2)
    a,std,history,(head,hstd)=helper().train_bounded_model(train,dev,clip=1.,**opts)
    b,_,again,_=helper().train_bounded_model(train,dev,clip=1.,**opts)
    assert history==again and all(torch.equal(x,z) for x,z in zip(a.parameters(),b.parameters()))
    np.testing.assert_array_equal(std.mean,X.mean(axis=0))
    clipped=np.clip(std.transform(X),-1,1)
    np.testing.assert_array_equal(hstd.mean,clipped.mean(axis=0))
    np.testing.assert_allclose(make_scorer(a,std)(dev[0]),make_scorer(head,hstd)(np.clip(std.transform(dev[0]),-1,1)),atol=3e-6,rtol=3e-6)
    path=tmp_path/'final.pt';save_scorer(str(path),a,std)
    np.testing.assert_array_equal(load_scorer(str(path))(dev[0]),make_scorer(a,std)(dev[0]))


def test_shared_clipping_prefix_mean_is_staff_loadable_and_matches_parents(tmp_path):
    raw=Standardizer(np.array([1.,2.,3.]),np.array([1.,2.,3.]))
    hstd=Standardizer(np.zeros(3),np.ones(3))
    paths=[]
    for seed,width in [(2,4),(3,5),(4,6)]:
        torch.manual_seed(seed)
        net,std=helper().embed_clipped_head(ScoringNetwork(3,width),raw,hstd,clip=5)
        path=tmp_path/f'seed{seed}.pt';save_scorer(str(path),net,std);paths.append(path)
    net,std=helper().merge_bounded_models(paths)
    assert net.hidden_sizes==[3,3,15]
    X=np.array([[1,2,3],[-1000,1,2],[10,1000,0]],dtype=np.float32)
    expected=np.mean([load_scorer(str(path))(X) for path in paths],axis=0)
    np.testing.assert_allclose(make_scorer(net,std)(X),expected,rtol=3e-6,atol=3e-6)
    out=tmp_path/'mean.pt';save_scorer(str(out),net,std)
    np.testing.assert_array_equal(load_scorer(str(out))(X),make_scorer(net,std)(X))


def test_shared_prefix_merge_rejects_incompatible_maps_scales_and_excess_width(tmp_path):
    std=Standardizer(np.zeros(2),np.ones(2));paths=[]
    for name,clip,raw,width in [('one',5,std,128),('clip',3,std,64),('scale',5,Standardizer(np.ones(2),np.ones(2)),64),('wide',5,std,192)]:
        net,raw=helper().embed_clipped_head(ScoringNetwork(2,width),raw,std,clip=clip)
        path=tmp_path/(name+'.pt');save_scorer(str(path),net,raw);paths.append(path)
    for pair in [[paths[0]],[paths[0],paths[1]],[paths[0],paths[2]],[paths[0],paths[3]]]:
        with pytest.raises(ValueError):helper().merge_bounded_models(pair)


def test_bounded_fixed_epoch_fit_exports_without_stopping_queries(tmp_path):
    torch.set_num_threads(1)
    X=np.tile(np.array([[0.,2.],[1.,0.],[100.,1.]],dtype=np.float32),(8,1))
    train=(X,np.tile([0,1,4],8),np.repeat(['t'+str(i) for i in range(8)],3))
    net,std,history,(head,hstd)=helper().train_bounded_model(train,None,clip=1.,
        fixed_epochs=True,seed=4,epochs=3,patience=1,hidden=8,
        queries_per_batch=4,pairs_per_query=6,top_k=2)
    assert len(history)==3 and all('dev_ndcg@10' not in h for h in history)
    np.testing.assert_array_equal(std.mean,X.mean(axis=0))
    probe=np.concatenate((X[:3],np.array([[-1000.,1000.],[1000.,-1000.]],dtype=np.float32)))
    expected=make_scorer(head,hstd)(np.clip(std.transform(probe),-1,1))
    path=tmp_path/'fixed-bounded.pt';save_scorer(str(path),net,std)
    np.testing.assert_allclose(load_scorer(str(path))(probe),expected,atol=3e-6,rtol=3e-6)


def test_weighted_bounded_mean_matches_the_fixed_convex_combination(tmp_path):
    raw=Standardizer(np.array([1.,2.,3.]),np.array([1.,2.,3.]));hs=Standardizer(np.zeros(3),np.ones(3))
    paths=[]
    for seed,width in [(3,4),(5,5)]:
        torch.manual_seed(seed);net,std=helper().embed_clipped_head(ScoringNetwork(3,width),raw,hs)
        path=tmp_path/f'parent{seed}.pt';save_scorer(str(path),net,std);paths.append(path)
    net,std=helper().merge_bounded_models(paths,weights=[2.,8.])
    X=np.array([[0.,1.,2.],[1000.,-1000.,0.],[1.,2.,3.]],dtype=np.float32)
    expected=.2*load_scorer(str(paths[0]))(X)+.8*load_scorer(str(paths[1]))(X)
    out=tmp_path/'weighted.pt';save_scorer(str(out),net,std)
    np.testing.assert_allclose(load_scorer(str(out))(X),expected,atol=3e-6,rtol=3e-6)
    assert net.hidden_sizes==[3,3,9]
    zero,std=helper().merge_bounded_models(paths,weights=[0.,1.])
    np.testing.assert_allclose(make_scorer(zero,std)(X),load_scorer(str(paths[1]))(X),atol=3e-6,rtol=3e-6)


@pytest.mark.parametrize('weights',[[1.],[0.,0.],[-1.,2.],[float('nan'),1.],[[1.,2.]]])
def test_weighted_bounded_mean_rejects_invalid_coefficients(tmp_path,weights):
    raw=Standardizer(np.zeros(2),np.ones(2));paths=[]
    for seed in [1,2]:
        net,std=helper().embed_clipped_head(ScoringNetwork(2,4),raw,raw)
        path=tmp_path/f'p{seed}.pt';save_scorer(str(path),net,std);paths.append(path)
    with pytest.raises(ValueError):helper().merge_bounded_models(paths,weights=weights)
