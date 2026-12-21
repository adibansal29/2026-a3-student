"""Guard the data and metric boundaries used by full-data baseline experiments."""
import hashlib
import json
import math

import numpy as np
import pytest

from harness.feature_io import read_svmlight_ltr, stack
from scripts.baseline_utils import batched_predict, cache_split, evaluate_scores, fused_predictions


def _input(tmp_path, text):
    path = tmp_path / 'input.txt'
    path.write_text(text, encoding='utf-8')
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_cache_preserves_sparse_features_labels_and_opaque_query_order(tmp_path):
    path, digest = _input(tmp_path, '# comment\n2.0 qid:007 1:0.5 3:1.5\n0 qid:007 2:2\n1 qid:z\n')
    X, y, qids = cache_split(path, tmp_path/'cache', n_features=3, expected_rows=3, expected_sha256=digest)
    np.testing.assert_array_equal(X, [[.5,0,1.5],[0,2,0],[0,0,0]])
    np.testing.assert_array_equal(y, [2,0,1])
    assert qids.tolist() == ['007','007','z']
    assert isinstance(X,np.memmap) and X.dtype == np.float32 and not X.flags.writeable
    for actual, expected in zip((X,y,qids),stack(read_svmlight_ltr(str(path),3))):
        np.testing.assert_array_equal(actual, expected)
    before=(tmp_path/'cache/X.npy').stat().st_mtime_ns
    again=cache_split(path,tmp_path/'cache',n_features=3,expected_rows=3,expected_sha256=digest)
    np.testing.assert_array_equal(again[0],X)
    assert (tmp_path/'cache/X.npy').stat().st_mtime_ns == before


@pytest.mark.parametrize('text,rows',[
    ('1 qid:a 0:1\n',1), ('1 qid:a 4:1\n',1), ('1 qid:a 1:1 1:2\n',1),
    ('1 qid:a 2:1 1:2\n',1), ('1 qid:a 1.5:1\n',1), ('1 qid:a 1:nan\n',1),
    ('1 qid:a 1:1e100\n',1), ('1 qid:a 1:2 garbage\n',1), ('1 qid: 1:1\n',1),
    ('5 qid:a 1:1\n',1), ('1.5 qid:a 1:1\n',1),
    ('1 qid:a 1:1\n0 qid:b 1:0\n0 qid:a 1:0\n',3),
    ('1 qid:a 1:1\n',2), ('1 qid:a 1:1\n0 qid:a 1:0\n',1),
])
def test_bad_data_is_rejected_without_publishing_a_complete_cache(tmp_path,text,rows):
    path,digest=_input(tmp_path,text)
    with pytest.raises(ValueError):
        cache_split(path,tmp_path/'cache',n_features=3,expected_rows=rows,expected_sha256=digest)
    assert not (tmp_path/'cache/manifest.json').exists()


def test_cache_rejects_changed_source_even_when_file_size_is_unchanged(tmp_path):
    path,digest=_input(tmp_path,'1 qid:a 1:1\n')
    cache_split(path,tmp_path/'cache',n_features=3,expected_rows=1,expected_sha256=digest)
    path.write_text('1 qid:a 1:2\n',encoding='utf-8')
    with pytest.raises(ValueError,match='checksum'):
        cache_split(path,tmp_path/'cache',n_features=3,expected_rows=1,expected_sha256=digest)


def test_cache_rejects_corrupted_derived_features(tmp_path):
    path,digest=_input(tmp_path,'1 qid:a 1:1\n')
    cache_split(path,tmp_path/'cache',n_features=3,expected_rows=1,expected_sha256=digest)
    X=np.load(tmp_path/'cache/X.npy',mmap_mode='r+')
    X[0,0]=99; X.flush(); del X
    with pytest.raises(ValueError,match='checksum'):
        cache_split(path,tmp_path/'cache',n_features=3,expected_rows=1,expected_sha256=digest)


def test_metrics_keep_ties_stable_include_zero_queries_and_use_true_relevant_count():
    result=evaluate_scores(np.zeros(5),np.array([4,0,2,0,0]),np.array(['a','a','a','b','b']))
    want=(15+3/2)/(15+3/math.log2(3))
    assert result['aggregate']['ndcg@10'] == pytest.approx(want/2)
    assert result['aggregate']['map@10'] == pytest.approx(5/12)
    assert result['num_queries_scored']==2
    assert result['per_query']['b']['ndcg@10']==0
    result=evaluate_scores(np.zeros(12),np.ones(12),np.array(['q']*12))
    assert result['aggregate']['ndcg@10']==pytest.approx(1)
    assert result['aggregate']['map@10']==pytest.approx(10/12)


@pytest.mark.parametrize('scores,labels,qids',[
    ([0],[1,2],['a']), ([float('nan')],[1],['a']),
    ([0,0,0],[1,1,1],['a','b','a']),
])
def test_metrics_reject_invalid_or_noncontiguous_inputs(scores,labels,qids):
    with pytest.raises(ValueError):
        evaluate_scores(scores,labels,qids)


@pytest.mark.parametrize('method,want',[
    ('rrf',[4/62,4/61,4/62,4/61]),('combsum',[0,4,0,4]),('combmnz',[0,16,0,16]),
])
def test_fusion_uses_only_each_queries_candidate_pool(method,want):
    X=np.zeros((4,136),dtype=np.float32)
    X[:,[109,107,119,124]]=np.array([1,2,10,20])[:,None]
    np.testing.assert_allclose(fused_predictions(X,np.array(['a','a','b','b']),method),want)


def test_batched_prediction_preserves_order_and_bounds_each_forward_call():
    sizes=[]
    def scorer(X):
        sizes.append(len(X))
        return X[:,0]*2
    result=batched_predict(scorer,np.arange(14).reshape(7,2),batch_size=3)
    np.testing.assert_array_equal(result,[0,4,8,12,16,20,24])
    assert sizes==[3,3,1]


@pytest.mark.parametrize('bad',[lambda X: np.zeros((len(X),1)),lambda X: np.full(len(X),np.nan)])
def test_batched_prediction_rejects_unusable_model_output(bad):
    with pytest.raises(ValueError):
        batched_predict(bad,np.zeros((2,3)),batch_size=1)
