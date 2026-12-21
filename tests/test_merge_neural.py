from scripts.merge_neural import merge_single_hidden

import numpy as np
import pytest
import torch

from harness.neural import ScoringNetwork, load_scorer, make_scorer, save_scorer
from harness.preprocessing import Standardizer


def test_fixed_average_is_one_plain_staff_loadable_mlp_and_preserves_parents(tmp_path):
    torch.manual_seed(7)
    parents = [ScoringNetwork(4, 3), ScoringNetwork(4, 5)]
    X = np.random.RandomState(4).normal(size=(50, 4)).astype(np.float32)
    std = Standardizer().fit(X)
    before = [[p.detach().clone() for p in net.parameters()] for net in parents]
    merged, merged_std = merge_single_hidden(parents, [std, std])
    assert merged.hidden_sizes == [8]
    expected = .5*(make_scorer(parents[0], std)(X)+make_scorer(parents[1], std)(X))
    actual = make_scorer(merged, merged_std)(X)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)
    path = tmp_path/'model.pt'
    save_scorer(str(path), merged, merged_std)
    blob = torch.load(path, weights_only=True)
    assert set(blob) == {'config', 'state_dict', 'standardizer'}
    np.testing.assert_array_equal(load_scorer(str(path))(X), actual)
    for net, saved in zip(parents, before):
        assert all(torch.equal(a, b) for a, b in zip(net.parameters(), saved))


@pytest.mark.parametrize('problem', ['width', 'depth', 'dimension', 'mean', 'std', 'count'])
def test_merge_rejects_incompatible_parents(problem):
    parents = [ScoringNetwork(4, 8), ScoringNetwork(4, 8)]
    std = Standardizer(np.zeros(4), np.ones(4))
    standards = [std, Standardizer(np.zeros(4), np.ones(4))]
    if problem == 'width':
        parents = [ScoringNetwork(4, 200), ScoringNetwork(4, 100)]
    elif problem == 'depth':
        parents[1] = ScoringNetwork(4, [8, 4])
    elif problem == 'dimension':
        parents[1] = ScoringNetwork(3, 8)
    elif problem == 'mean':
        standards[1].mean[0] = 1
    elif problem == 'std':
        standards[1].std[0] = 2
    elif problem == 'count':
        parents = parents[:1]
    with pytest.raises(ValueError):
        merge_single_hidden(parents, standards)


def test_three_parent_average_fits_maximum_width_and_matches_independent_scores(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(9)
    parents = [ScoringNetwork(4, width) for width in [64, 128, 64]]
    X = np.random.RandomState(3).normal(size=(41, 4)).astype(np.float32)
    std = Standardizer().fit(X)
    saved = [[parameter.detach().clone() for parameter in net.parameters()] for net in parents]
    merged, merged_std = merge_single_hidden(parents, [std, std, std])
    expected = sum(make_scorer(parent, std)(X).astype(np.float64) for parent in parents)/3
    assert merged.hidden_sizes == [256]
    np.testing.assert_allclose(make_scorer(merged, merged_std)(X), expected, atol=2e-7, rtol=2e-6)
    artifact = tmp_path/'three.pt'
    save_scorer(str(artifact), merged, merged_std)
    np.testing.assert_array_equal(load_scorer(str(artifact))(X), make_scorer(merged, merged_std)(X))
    for parent, before in zip(parents, saved):
        assert all(torch.equal(a, b) for a, b in zip(parent.parameters(), before))


@pytest.mark.parametrize('problem', ['third_dimension', 'third_standardizer', 'total_width'])
def test_three_parent_merge_validates_every_parent(problem):
    parents = [ScoringNetwork(4, 64), ScoringNetwork(4, 128), ScoringNetwork(4, 64)]
    std = Standardizer(np.zeros(4), np.ones(4))
    standards = [std, std, Standardizer(np.zeros(4), np.ones(4))]
    if problem == 'third_dimension':
        parents[2] = ScoringNetwork(3, 64)
    elif problem == 'third_standardizer':
        standards[2].mean[0] = 1
    else:
        parents[2] = ScoringNetwork(4, 65)
    with pytest.raises(ValueError):
        merge_single_hidden(parents, standards)


def test_three_parent_cli_evaluates_all_models_and_writes_staff_artifact(tmp_path):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    from scripts.baseline_utils import file_sha256
    torch.manual_seed(11)
    X = np.column_stack([np.tile(np.arange(3), 4), np.repeat(np.arange(4), 3), np.ones(12)]).astype(np.float32)
    std = Standardizer().fit(X)
    parents = []
    for index, width in enumerate([64, 128, 64]):
        path = tmp_path/f'parent{index}.pt'
        save_scorer(str(path), ScoringNetwork(3, width), std)
        parents.append(path)
    config = {'cache_dir':str(tmp_path/'cache'), 'data':{}}
    for split in ['train', 'dev']:
        source = tmp_path/f'{split}.txt'
        source.write_text(''.join(f'{i%3} qid:{split}{i//3} 1:{X[i,0]} 2:{X[i,1]} 3:1\n' for i in range(12)))
        config['data'][split] = {'path':str(source),'features':3,'rows':12,'sha256':file_sha256(source)}
    config_path = tmp_path/'data.json'
    config_path.write_text(json.dumps(config))
    out = tmp_path/'out'
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1]/'scripts/merge_neural.py'),
                             '--parents', *map(str,parents), '--data-config',str(config_path),'--out',str(out)],
                            cwd=tmp_path,capture_output=True,text=True,timeout=60,
                            env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    assert result.returncode == 0, result.stdout+result.stderr
    report = json.loads((out/'metrics.json').read_text())
    assert report['status']=='complete' and report['reload_matches']
    assert report['params']['hidden']==[256]
    assert report['params']['combination_weights']==pytest.approx([1/3]*3)
    expected = sum(load_scorer(str(path))(X).astype(np.float64) for path in parents)/3
    actual = np.load(out/'dev-scores.npy',allow_pickle=False)
    np.testing.assert_allclose(actual, expected,atol=2e-7,rtol=2e-6)
    np.testing.assert_array_equal(actual, load_scorer(str(out/'pairwise_model.pt'))(X))
    assert report['dev']['num_queries_scored']==4
