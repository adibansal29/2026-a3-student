import json
from pathlib import Path

import numpy as np

from scripts.baseline_utils import file_sha256
from scripts import run_pairwise_trial
from submission import pointwise_pairwise as pp


def test_batched_standardization_is_bit_identical_to_staff():
    from harness.preprocessing import Standardizer
    rng = np.random.RandomState(5)
    X = (rng.randn(37, 9)*100).astype(np.float32)
    std = Standardizer().fit(X)
    np.testing.assert_array_equal(pp._standardize_batches(std, X, batch_size=7), std.transform(X))


def test_trial_checks_data_and_records_loadable_artifact(tmp_path):
    config = {'cache_dir': 'cache', 'data': {}}
    for split in ['train', 'dev']:
        path = tmp_path/f'{split}.txt'
        text = ''.join(f'{row%3} qid:{split}{row//3} 1:{row%3} 2:1\n' for row in range(12))
        path.write_text(text)
        config['data'][split] = {'path':path.name, 'rows':12, 'features':2, 'sha256':file_sha256(path)}
    config_path = tmp_path/'data.json'
    config_path.write_text(json.dumps(config))
    options = {'seed':0, 'neural': {'epochs':2, 'patience':2, 'hidden':[8], 'threads':1,
                                   'lr':.001, 'batch_size':8, 'pairs_per_query':8, 'pair_weighting':'ndcg'}}
    output = tmp_path/'output'
    report = run_pairwise_trial.run_trial(config_path, output, options, root=tmp_path)
    saved = json.loads((output/'metrics.json').read_text())
    assert saved == report
    assert report['status'] == 'complete' and report['reload_matches']
    assert report['dev']['num_queries_scored'] == 4
    assert len(json.loads((output/'history.json').read_text())) == 2
    assert report['memory']['peak_working_set_mib'] > 0
    assert (output/'pairwise_model.pt').is_file()
    assert report['artifact']['sha256'] == file_sha256(output/'pairwise_model.pt')
