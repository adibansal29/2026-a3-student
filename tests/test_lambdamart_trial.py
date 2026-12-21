"""Guard query isolation, fixed-duration CV, truthful metrics and safe artifacts."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def worker():
    path = Path(__file__).resolve().parents[1] / 'scripts/run_lambdamart_trial.py'
    assert path.is_file(), 'Part 8 LambdaMART worker is not implemented'
    spec = importlib.util.spec_from_file_location('lgb_trial', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def data():
    q = np.repeat([str(i) for i in range(10)], 8)
    y = np.tile([0, 1, 2, 3, 0, 1, 2, 3], 10)
    x = np.column_stack((y, np.arange(80) % 3)).astype(np.float32)
    return (x, y, q), [[str(2*i), str(2*i+1)] for i in range(5)]


def params():
    return {'num_leaves': 3, 'learning_rate': .1, 'min_data_in_leaf': 1,
            'lambda_l2': 1., 'feature_fraction': 1., 'bagging_fraction': 1.,
            'bagging_freq': 0, 'lambdarank_truncation_level': 13}


def test_query_partition_keeps_all_documents_and_source_order():
    module = worker()
    folds = [['a'], ['b'], ['c']]
    rows = module.fold_rows(np.array(['a', 'a', 'b', 'c', 'c']), folds)
    assert [a.tolist() for a in rows] == [[0, 1], [2], [3, 4]]


@pytest.mark.parametrize('qids,folds', [
    (['a', 'b'], [['a'], ['a', 'b']]),
    (['a', 'b'], [['a'], ['c']]),
    (['a', 'b'], [['a', 'b'], []]),
    (['a', 'b', 'a'], [['a'], ['b']]),
])
def test_partition_rejects_overlap_missing_empty_and_interleaved_queries(qids, folds):
    with pytest.raises(ValueError):
        worker().fold_rows(np.array(qids), folds)


def test_fixed_cv_artifact_and_scores_match_independent_staff_metrics(tmp_path):
    import lightgbm as lgb
    from harness.metrics import mean_ndcg_from_scores
    module = worker(); dataset, folds = data()
    report = module.run_trial(dataset, folds, fold=0, params=params(), trees=[1, 4],
                              out_dir=tmp_path/'fit', threads=1, seed=0)
    model = lgb.Booster(model_file=str(tmp_path/'fit/model.txt'))
    assert report['train_queries'] == 8
    assert report['validation_queries'] == 2
    assert report['early_stopping'] is False
    assert [r['trees'] for r in report['curve']] == [1, 4]
    assert model.num_trees() == 4
    x, y, q = dataset
    mask = np.isin(q, ['0', '1'])
    for row in report['curve']:
        expected = mean_ndcg_from_scores(model.predict(x[mask], num_iteration=row['trees'], num_threads=1),
                                         y[mask], q[mask], k=10)
        assert row['validation']['ndcg@10'] == pytest.approx(expected, abs=1e-14)
    with pytest.raises(FileExistsError):
        module.run_trial(dataset, folds, fold=0, params=params(), trees=[1, 4],
                         out_dir=tmp_path/'fit', threads=1, seed=0)


def test_validation_label_changes_cannot_change_training_or_tree_counts(tmp_path):
    module = worker(); original, folds = data()
    x, y, q = original
    changed = y.copy(); changed[np.isin(q, ['0', '1'])] = 0
    first = module.run_trial(original, folds, fold=0, params=params(), trees=[1, 4],
                             out_dir=tmp_path/'a', threads=1, seed=2)
    second = module.run_trial((x, changed, q), folds, fold=0, params=params(), trees=[1, 4],
                              out_dir=tmp_path/'b', threads=1, seed=2)
    assert (tmp_path/'a/model.txt').read_bytes() == (tmp_path/'b/model.txt').read_bytes()
    assert first['curve'][-1]['validation']['ndcg@10'] > second['curve'][-1]['validation']['ndcg@10']
    assert [r['trees'] for r in second['curve']] == [1, 4]


@pytest.mark.parametrize('bad', [{'objective': 'regression'}, {'num_threads': 5},
                                {'early_stopping_round': 1}, {'feature_fraction': 0},
                                {'num_leaves': 1}, {'lambda_l2': float('nan')}])
def test_invalid_or_uncontrolled_parameters_are_rejected(tmp_path, bad):
    module = worker(); dataset, folds = data()
    with pytest.raises(ValueError):
        module.run_trial(dataset, folds, fold=0, params={**params(), **bad}, trees=[2],
                         out_dir=tmp_path/'bad', threads=1, seed=0)
    assert not (tmp_path/'bad/model.txt').exists()


@pytest.mark.parametrize('trees', [[0], [3, 1], [1, 1], [1.5], []])
def test_invalid_fixed_duration_sweeps_are_rejected(tmp_path, trees):
    module = worker(); dataset, folds = data()
    with pytest.raises(ValueError):
        module.run_trial(dataset, folds, fold=0, params=params(), trees=trees,
                         out_dir=tmp_path/'bad', threads=1, seed=0)


def test_final_artifact_uses_frozen_count_and_is_independent_of_dev_labels(tmp_path):
    import lightgbm as lgb
    module = worker(); train, folds = data(); x, y, q = train
    dev = (x[:16], y[:16], np.repeat(['dev-a', 'dev-b'], 8))
    other = (dev[0], np.zeros(16, dtype=np.int64), dev[2])
    a = module.run_trial(train, folds, fold=None, params=params(), trees=[1, 4],
                         out_dir=tmp_path/'a', threads=1, seed=0, dev=dev, export_trees=1)
    b = module.run_trial(train, folds, fold=None, params=params(), trees=[1, 4],
                         out_dir=tmp_path/'b', threads=1, seed=0, dev=other, export_trees=1)
    assert a['train_queries'] == 10 and a['validation_queries'] == 2
    assert (tmp_path/'a/model.txt').read_bytes() == (tmp_path/'b/model.txt').read_bytes()
    assert lgb.Booster(model_file=str(tmp_path/'a/model.txt')).num_trees() == 1
    assert a['curve'][-1]['validation']['ndcg@10'] > b['curve'][-1]['validation']['ndcg@10']
    assert a['export_trees'] == 1


def test_cv_aggregation_reports_sample_sd_and_requires_every_fold():
    module = worker()
    reports = [{'fold': i, 'params': params(), 'curve': [
        {'trees': 100, 'train': {'ndcg@10': .8, 'map@10': .5},
         'validation': {'ndcg@10': value, 'map@10': .4}}]}
        for i, value in enumerate([.4, .5, .6, .7, .8])]
    summary = module.summarize_cv(reports, folds=5)
    assert summary[0]['validation_mean']['ndcg@10'] == pytest.approx(.6)
    assert summary[0]['validation_std_ddof1']['ndcg@10'] == pytest.approx(.158113883008419)
    assert summary[0]['validation_train_ratio']['ndcg@10'] == pytest.approx(.75)
    with pytest.raises(ValueError):
        module.summarize_cv(reports[:4], folds=5)
    with pytest.raises(ValueError):
        module.summarize_cv([*reports[:4], reports[0]], folds=5)


def test_cli_reads_only_train_for_cv_and_verifies_its_source_hash(tmp_path):
    import subprocess, sys, hashlib
    module = worker()
    source = tmp_path/'train.txt'
    source.write_text(''.join(f'{label} qid:{q} 1:{label} 2:{i%2}\n'
                              for q in range(10) for i, label in enumerate([0,1,2,3])))
    settings = {'cache_dir': str(tmp_path/'cache'), 'data': {'train': {
        'path': str(source), 'features': 2, 'rows': 40,
        'sha256': hashlib.sha256(source.read_bytes()).hexdigest()},
        'dev': {'path': str(tmp_path/'does-not-exist.txt')}}}
    (tmp_path/'data.json').write_text(json.dumps(settings))
    (tmp_path/'folds.json').write_text(json.dumps({'folds': [[str(2*i), str(2*i+1)] for i in range(5)]}))
    spec = {'fold': 0, 'params': params(), 'trees': [1, 3], 'threads': 1, 'seed': 0}
    (tmp_path/'trial.json').write_text(json.dumps(spec))
    cmd = [sys.executable, module.__file__, '--data-config', str(tmp_path/'data.json'),
           '--folds', str(tmp_path/'folds.json'), '--trial', str(tmp_path/'trial.json'),
           '--out', str(tmp_path/'output')]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
    assert done.returncode == 0, done.stdout + done.stderr
    saved = json.loads((tmp_path/'output/metrics.json').read_text())
    assert saved['fold'] == 0 and saved['validation_queries'] == 2
    source.write_text(source.read_text().replace('3 qid:9', '2 qid:9'))
    done = subprocess.run([*cmd[:-1], str(tmp_path/'changed')], capture_output=True, text=True, timeout=40)
    assert done.returncode != 0 and 'checksum' in done.stderr.lower()


def test_cv_selection_prefers_simpler_near_tie_but_rejects_a_clear_score_loss():
    module = worker()
    candidates = [
        {'id': 'large', 'trees': 1600, 'params': {'num_leaves': 127}, 'ndcg': .6000},
        {'id': 'small', 'trees': 800, 'params': {'num_leaves': 31}, 'ndcg': .5998},
        {'id': 'too-low', 'trees': 100, 'params': {'num_leaves': 15}, 'ndcg': .5980},
    ]
    assert module.choose_candidate(candidates, tolerance=.0005)['id'] == 'small'
    assert module.choose_candidate(candidates, tolerance=0)['id'] == 'large'
    with pytest.raises(ValueError):
        module.choose_candidate([{**candidates[0], 'ndcg': float('nan')}])
