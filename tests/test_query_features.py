"""Query-local features: hand-computed ranks and actual serialized inference."""
import importlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from submission import ranking


def qf():
    return importlib.import_module('submission.query_features')


def test_ranks_use_average_ties_and_constants_have_no_false_preference():
    X=np.array([[10,7],[30,7],[30,7],[50,7]],dtype=np.float32)
    np.testing.assert_allclose(qf().transform_query_features(X,'rank'),
                               [[0,.5],[.5,.5],[.5,.5],[1,.5]])
    np.testing.assert_array_equal(X,[[10,7],[30,7],[30,7],[50,7]])


def test_query_ranks_preserve_missing_values_and_normalize_only_observed_rows():
    result=qf().transform_query_features([[5,np.nan],[np.nan,np.nan],[10,3]],'rank')
    np.testing.assert_allclose(result,[[0,np.nan],[np.nan,np.nan],[1,.5]],equal_nan=True)


def test_raw_plus_rank_orders_columns_and_handles_singletons_and_empty_queries():
    np.testing.assert_array_equal(qf().transform_query_features([[4,9]],'raw_rank'),[[4,9,.5,.5]])
    assert qf().transform_query_features(np.empty((0,3)),'raw_rank').shape==(0,6)


def test_strictly_increasing_rescaling_preserves_each_column_rank():
    X=np.array([[-3,5],[1,1],[4,8],[1,5]],dtype=np.float32)
    np.testing.assert_array_equal(qf().transform_query_features(X,'rank'),
        qf().transform_query_features(X*[10,.5]+[27,-9],'rank'))


@pytest.mark.parametrize('mode', ['rank','raw_rank'])
def test_model_schema_round_trip_without_hardcoded_feature_count(mode):
    names=qf().query_feature_names(7,mode)
    assert qf().infer_query_feature_mode(names)==(mode,7)
    assert len(names)==(14 if mode=='raw_rank' else 7)
    assert qf().infer_query_feature_mode(['Column_0','Column_1'])==('raw',2)


@pytest.mark.parametrize('names', [
    ['qr1_rank_0','qr1_rank_2'], ['qr1_raw_0','qr1_rank_1'],
    ['qr1_rank_0','Column_1'],
])
def test_malformed_reserved_schema_is_rejected_instead_of_silently_scoring_raw(names):
    with pytest.raises(ValueError):qf().infer_query_feature_mode(names)


@pytest.mark.parametrize('X,mode', [([1,2],'rank'), ([[1,2]],'mystery')])
def test_invalid_feature_shape_or_mode_is_rejected(X,mode):
    with pytest.raises(ValueError):qf().transform_query_features(X,mode)


def test_prepared_rank_model_applies_query_features_before_actual_lightgbm_prediction(tmp_path):
    X=np.tile([[0.],[.5],[1.]],(3,1));y=np.tile([0.,1.,2.],3)
    model=lgb.train({'objective':'regression','verbosity':-1,'num_threads':1,
        'min_data_in_leaf':1,'num_leaves':3,'learning_rate':.5},
        lgb.Dataset(X,label=y,feature_name=['qr1_rank_0']),num_boost_round=4)
    path=tmp_path/'rank.txt';model.save_model(str(path));ranking.prepare(str(path))
    actual=ranking.rerank_with_ltr('q',['a','b','c','b'],{'a':[10.],'b':[20.],'c':[30.],'outside':[99.]},3)
    assert [d for d,_ in actual]==['c','b','a']
    expected=model.predict(np.array([[0.],[.5],[1.]]),num_threads=1)
    np.testing.assert_allclose([v for _,v in actual],expected[::-1])


def test_loading_native_model_after_rank_model_restores_untransformed_scoring(tmp_path):
    X=np.tile([[0.],[.5],[1.]],(3,1));y=np.tile([0.,1.,2.],3)
    for names,stem in [(['qr1_rank_0'],'rank'),(['Column_0'],'native')]:
        model=lgb.train({'objective':'regression','verbosity':-1,'num_threads':1,
            'min_data_in_leaf':1,'num_leaves':3,'learning_rate':.5},
            lgb.Dataset(X,label=y,feature_name=names),num_boost_round=4)
        path=tmp_path/(stem+'.txt');model.save_model(str(path));ranking.prepare(str(path))
    actual=ranking.rerank_with_ltr('q',['a','b'],{'a':[20.],'b':[10.]},2)
    assert [d for d,_ in actual]==['a','b']
    np.testing.assert_allclose([v for _,v in actual],model.predict([[20.],[10.]],num_threads=1))
