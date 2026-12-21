"""Independent numeric-tree semantics; no optional trainer dependency required."""
import copy
import numpy as np
import lightgbm as lgb
import pytest

NAMES=['qf2_raw_0','qf2_rank_0','qf2_minmax_0']


def document(base='3.75E-1'):
    tree={'tree_param':{'num_nodes':'5','num_feature':'3','num_deleted':'0','size_leaf_vector':'1'},
          'left_children':[1,3,-1,-1,-1],'right_children':[2,4,-1,-1,-1],
          'split_indices':[0,2,0,0,0],'split_conditions':[.5,0.,.125,-.25,.75],
          'split_type':[0]*5,'default_left':[1,0,0,0,0],
          'sum_hessian':[6.,4.,2.,1.,3.],'loss_changes':[.6,.2,0.,0.,0.],
          'categories':[],'categories_nodes':[]}
    constant={'tree_param':{'num_nodes':'1','num_feature':'3','num_deleted':'0','size_leaf_vector':'1'},
          'left_children':[-1],'right_children':[-1],'split_indices':[0],
          'split_conditions':[-.0625],'split_type':[0],'default_left':[0],
          'sum_hessian':[6.],'loss_changes':[0.],'categories':[],'categories_nodes':[]}
    return {'version':[3,0,5],'learner':{'feature_names':NAMES.copy(),'feature_types':[],
        'learner_model_param':{'base_score':base,'num_class':'0','num_feature':'3','num_target':'1'},
        'objective':{'name':'rank:ndcg'},'gradient_booster':{'name':'gbtree','model':{
        'gbtree_model_param':{'num_trees':'2','num_parallel_tree':'1'},
        'tree_info':[0,0],'iteration_indptr':[0,1,2],'trees':[tree,constant]}}}}


@pytest.mark.parametrize('base',['3.75E-1','[-1.25E-1]'])
@pytest.mark.parametrize('prefix',[1,2])
def test_numeric_export_preserves_strict_threshold_missing_bias_and_prefix(tmp_path,base,prefix):
    from scripts.convert_xgboost_ranker import convert_xgboost_ranker,canonicalize_dense_features
    import json
    doc=document(base);before=copy.deepcopy(doc)
    below=np.nextafter(np.float32(.5),np.float32(-np.inf));above=np.nextafter(np.float32(.5),np.float32(np.inf))
    X=canonicalize_dense_features(np.array([[below,1,-1],[.5,1,-1],[above,0,0],[np.nan,0,-1],
                [np.nan,0,np.nan],[0,0,0],[0,0,-1e-34],
                [0,0,np.nextafter(np.float32(0),np.float32(-np.inf))]],dtype=np.float32))
    bias=json.loads(base);bias=bias[0] if isinstance(bias,list) else bias
    expected=np.array([-.25,.125,.125,-.25,.75,.75,-.25,.75])+bias-(.0625 if prefix==2 else 0.)
    native=convert_xgboost_ranker(doc,NAMES,num_iteration=prefix)
    path=tmp_path/'model.txt';native.save_model(str(path));restored=lgb.Booster(model_file=str(path))
    np.testing.assert_array_equal(restored.predict(X,num_threads=1),expected)
    assert restored.num_trees()==prefix and restored.feature_name()==NAMES
    assert doc==before


def test_dense_input_canonicalization_matches_native_near_zero_semantics_without_mutation():
    from scripts.convert_xgboost_ranker import canonicalize_dense_features
    X=np.array([[-1e-34,-1e-36,0,1e-36,1e-34,np.nan]],dtype=np.float32);before=X.copy()
    actual=canonicalize_dense_features(X)
    np.testing.assert_array_equal(actual,np.array([[-1e-34,0,0,0,1e-34,np.nan]],dtype=np.float32))
    np.testing.assert_array_equal(X,before)
    assert actual.dtype==np.float32
    with pytest.raises(ValueError):canonicalize_dense_features([[np.inf]])


@pytest.mark.parametrize('problem',['objective','dart','outputs','feature_names','categorical',
    'cycle','orphan','child','nonfinite_leaf','nonfinite_split','array_length','deleted','parallel','prefix'])
def test_ambiguous_or_unsupported_models_are_rejected(problem):
    from scripts.convert_xgboost_ranker import convert_xgboost_ranker
    doc=document();learner=doc['learner'];g=learner['gradient_booster'];m=g['model'];t=m['trees'][0];prefix=None
    if problem=='objective':learner['objective']['name']='reg:squarederror'
    elif problem=='dart':g['name']='dart'
    elif problem=='outputs':learner['learner_model_param']['num_target']='2'
    elif problem=='feature_names':learner['feature_names'][0]='different'
    elif problem=='categorical':t['split_type'][0]=1
    elif problem=='cycle':t['left_children'][0]=0
    elif problem=='orphan':t['left_children'][0]=3
    elif problem=='child':t['right_children'][0]=99
    elif problem=='nonfinite_leaf':t['split_conditions'][3]=float('nan')
    elif problem=='nonfinite_split':t['split_conditions'][0]=float('inf')
    elif problem=='array_length':t['default_left'].pop()
    elif problem=='deleted':t['tree_param']['num_deleted']='1'
    elif problem=='parallel':m['gbtree_model_param']['num_parallel_tree']='2'
    else:prefix=3
    with pytest.raises(ValueError):convert_xgboost_ranker(doc,NAMES,num_iteration=prefix)
