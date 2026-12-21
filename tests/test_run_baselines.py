import numpy as np
import pytest

from harness.neural import load_scorer
from scripts.run_baselines import run_learned_baseline


@pytest.mark.parametrize('kind',['lambdamart','pointwise','pairwise'])
def test_baseline_saves_loadable_models_and_reports_every_query(tmp_path,kind):
    # A shifted DEV detects accidentally fitting preprocessing on combined data.
    rng=np.random.RandomState(2)
    X=rng.randn(24,4).astype(np.float32)
    y=np.tile([0,1,2,3],6)
    train=(X,y,np.repeat(['a','b','c','d','e','f'],4))
    dev=(X[:8]+10,y[:8],np.repeat(['v','w'],4))
    config={'seed':0,'threads':1,'trees':2,'num_leaves':3,'learning_rate':.05,
            'min_data_in_leaf':2,'lambda_l2':1,
            'neural':{'epochs':2,'batch_size':8,'lr':.001,'pairs_per_query':8,
                      'patience':2,'hidden':[8],'threads':1}}
    result=run_learned_baseline(kind,train,dev,tmp_path,config)
    assert result['train']['num_queries_scored']==6 and result['dev']['num_queries_scored']==2
    assert set(result['dev']['per_query'])=={'v','w'}
    assert result['reload_matches'] is True
    assert 0<=result['dev']['aggregate']['ndcg@10']<=1
    assert result['artifact']['size_bytes']>0
    if kind!='lambdamart':
        import torch
        artifact=tmp_path/f'{kind}_model.pt'
        blob=torch.load(artifact,weights_only=True)
        np.testing.assert_allclose(blob['standardizer']['mean'],X.mean(axis=0),rtol=1e-6,atol=1e-7)
        assert len(result['history'])==2
        assert result['best_epoch'] in [1,2]
        assert np.isfinite(load_scorer(str(artifact))(dev[0])).all()
