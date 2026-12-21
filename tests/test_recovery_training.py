"""Reproduction must preserve query-local features and declared fitting splits."""
import importlib
import numpy as np
import pytest


def helper():return importlib.import_module('scripts.reproduce_recovery')


def test_group_transform_does_not_mix_query_scales_or_split_ties():
    X=np.array([[1],[2],[100],[200]],dtype=np.float32)
    np.testing.assert_array_equal(helper().transform_grouped(X,['a','a','b','b'],'rank'),[[0],[1],[0],[1]])
    with pytest.raises(ValueError):helper().transform_grouped(X,['a','b','a','b'],'rank')


def data(prefix):
    X=np.tile(np.array([[0.,4.],[1.,2.],[3.,1.]],dtype=np.float32),(8,1))
    return X,np.tile([0,1,4],8),np.repeat([prefix+str(i) for i in range(8)],3)


def test_frozen_fit_declares_pooled_rows_and_reload_matches_query_runtime(tmp_path):
    from submission import ranking
    choice={'id':'toy','mode':'raw_rank','params':{'num_leaves':3,'min_data_in_leaf':1,'lambda_l2':1},'trees':5,
            'common':{'learning_rate':.1,'max_bin':15},'seeds':[0,1]}
    train,dev=data('t'),data('v')
    r=helper().fit_frozen_family(train,dev,choice,tmp_path/'pooled',fit_dev=True)
    assert r['fit_rows']==48 and r['fit_queries']==16 and r['dev_is_in_sample']
    assert r['num_trees']==10 and r['model_features']==4
    ranking.prepare(str(tmp_path/'pooled/model.txt'))
    raw=np.array([[5.,8.],[10.,6.],[15.,1.]],dtype=np.float32)
    actual=ranking.rerank_with_ltr('new',['a','b','c'],dict(zip(['a','b','c'],raw.tolist())),3)
    import lightgbm as lgb
    from submission.query_features import transform_query_features
    expected=lgb.Booster(model_file=str(tmp_path/'pooled/model.txt')).predict(transform_query_features(raw,'raw_rank'),num_threads=1)
    np.testing.assert_allclose([dict(actual)[d] for d in ['a','b','c']],expected)
    with pytest.raises(FileExistsError):helper().fit_frozen_family(train,dev,choice,tmp_path/'pooled',fit_dev=True)


def test_dev_reporting_without_fitting_does_not_change_model_when_labels_change(tmp_path):
    import lightgbm as lgb
    choice={'id':'toy','mode':'raw','params':{'num_leaves':3,'min_data_in_leaf':1},'trees':5,
            'common':{'learning_rate':.1},'seeds':[0]}
    train,dev=data('t'),data('v');changed=(dev[0],4-dev[1],dev[2])
    a=helper().fit_frozen_family(train,dev,choice,tmp_path/'one',fit_dev=False)
    b=helper().fit_frozen_family(train,changed,choice,tmp_path/'two',fit_dev=False)
    first=lgb.Booster(model_file=str(tmp_path/'one/model.txt'))
    second=lgb.Booster(model_file=str(tmp_path/'two/model.txt'))
    np.testing.assert_array_equal(first.predict(train[0],num_threads=1),second.predict(train[0],num_threads=1))
    assert not a['dev_is_in_sample'] and a['fit_queries']==8 and b['fit_queries']==8
