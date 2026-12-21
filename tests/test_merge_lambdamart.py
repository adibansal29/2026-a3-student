"""A single ordinary LightGBM file must reproduce an average of parent rankers."""
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pytest


def _parent(seed=0, width=6, names=None, rounds=9):
    rng=np.random.RandomState(7)
    X=rng.normal(size=(240,width)).astype(np.float32)
    y=np.tile(np.arange(4),60)
    data=lgb.Dataset(X,label=y,group=[20]*12,feature_name=names or 'auto')
    model=lgb.train({'objective':'lambdarank','num_leaves':7,'min_data_in_leaf':5,
        'learning_rate':.1,'feature_fraction':.8,'bagging_fraction':.8,'bagging_freq':1,
        'seed':seed,'num_threads':1,'deterministic':True,'force_col_wise':True,'verbose':-1},data,num_boost_round=rounds)
    return model,X


@pytest.mark.parametrize('members', [1,3,5])
def test_equal_mean_survives_pristine_lightgbm_save_and_reload(tmp_path,members):
    from scripts.merge_lambdamart import merge_boosters
    parents=[_parent(seed)[0] for seed in range(members)]
    _,X=_parent(); X=np.vstack([X,np.zeros((3,6)),np.full((1,6),np.nan)])
    before=[p.model_to_string() for p in parents]
    expected=np.mean([p.predict(X,num_threads=1) for p in parents],axis=0)
    model=merge_boosters(parents)
    output=tmp_path/'model.txt';model.save_model(str(output))
    reloaded=lgb.Booster(model_file=str(output))
    np.testing.assert_allclose(reloaded.predict(X,num_threads=1),expected,rtol=0,atol=2e-14)
    assert reloaded.num_trees()==sum(p.num_trees() for p in parents)
    assert [p.model_to_string() for p in parents]==before


def test_unequal_normalized_weights_and_fixed_parent_prefix(tmp_path):
    from scripts.merge_lambdamart import merge_boosters
    a,X=_parent(1,rounds=11);b,_=_parent(2,rounds=13)
    expected=(2*a.predict(X,num_iteration=4,num_threads=1)+b.predict(X,num_iteration=4,num_threads=1))/3
    model=merge_boosters([a,b],weights=[2,1],num_iteration=4)
    assert model.num_trees()==8
    np.testing.assert_allclose(model.predict(X,num_threads=1),expected,rtol=0,atol=2e-14)


@pytest.mark.parametrize('weights', [[0,0],[-1,2],[np.nan,1],[np.inf,1],[1]])
def test_invalid_average_weights_are_rejected(weights):
    from scripts.merge_lambdamart import merge_boosters
    model,_=_parent()
    with pytest.raises(ValueError):merge_boosters([model,model],weights=weights)


@pytest.mark.parametrize('kind',['width','feature_order','objective'])
def test_incompatible_parent_models_are_rejected(kind):
    from scripts.merge_lambdamart import merge_boosters
    a,X=_parent()
    if kind=='width':b,_=_parent(width=5)
    elif kind=='feature_order':b,_=_parent(names=['Column_1','Column_0','Column_2','Column_3','Column_4','Column_5'])
    else:
        b=lgb.train({'objective':'regression','num_threads':1,'verbose':-1},
                    lgb.Dataset(X,label=np.arange(len(X))%4),num_boost_round=2)
    with pytest.raises(ValueError):merge_boosters([a,b])


def test_empty_parent_list_is_rejected():
    from scripts.merge_lambdamart import merge_boosters
    with pytest.raises(ValueError):merge_boosters([])


def test_prefix_larger_than_a_parent_is_rejected():
    from scripts.merge_lambdamart import merge_boosters
    parent,_=_parent(rounds=4)
    with pytest.raises(ValueError):merge_boosters([parent],num_iteration=5)


def test_output_does_not_overwrite_a_parent_or_an_existing_file(tmp_path):
    from scripts.merge_lambdamart import merge_files
    parent,_=_parent();source=tmp_path/'parent.txt';parent.save_model(str(source));before=source.read_bytes()
    with pytest.raises(FileExistsError):merge_files([source],source)
    assert source.read_bytes()==before
    destination=tmp_path/'merged.txt'
    report=merge_files([source,source],destination)
    assert report['trees']==2*parent.num_trees()
    loaded=lgb.Booster(model_file=str(destination))
    assert loaded.num_feature()==6


def test_pristine_reload_keeps_prediction_within_four_cpu_threads(tmp_path):
    from scripts.merge_lambdamart import merge_boosters
    parent,_=_parent()
    output=tmp_path/'model.txt';merge_boosters([parent,parent]).save_model(str(output))
    loaded=lgb.Booster(model_file=str(output))
    assert loaded.params.get('num_threads')==4
