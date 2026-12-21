"""Transfer training uses validation honestly and exports a deterministic ranker."""
import builtins
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from submission import recipe, ranking


def _inputs(tmp_path):
    paths = []
    for split, seed in [('train', 21), ('vali', 22)]:
        rng = np.random.RandomState(seed)
        lines = []
        for q in range(12):
            for row in range(12):
                label = row % 3
                x = label + rng.normal(scale=.1)
                lines.append(f'{label} qid:{q} 1:{x:.7f} 7:{rng.normal():.7f}')
        path = tmp_path / (split + '.txt')
        path.write_text('\n'.join(lines) + '\n')
        paths.append(path)
    return paths


def test_validation_metric_keeps_zero_relevance_queries_and_stable_ties():
    labels = np.array([3, 0, 0, 0, 2])
    evaluate = recipe._make_ndcg_evaluator(labels, np.array([2, 2, 1]))
    name, score, higher_is_better = evaluate(np.array([0., 1., 0., 0., 0.]), None)
    assert score == pytest.approx(.5436432511904858, abs=1e-15)
    assert higher_is_better is True and name == 'staff_ndcg@10'


def test_validation_metric_matches_staff_at_cutoff_ten():
    from harness.metrics import mean_ndcg_from_scores
    rng = np.random.RandomState(4)
    groups = np.array([27, 4, 1, 13])
    labels = rng.randint(0, 5, size=45)
    labels[27:31] = 0
    scores = rng.randint(-2, 3, size=45).astype(float)
    actual = recipe._make_ndcg_evaluator(labels, groups)(scores, None)[1]
    expected = mean_ndcg_from_scores(scores, labels, np.repeat(np.arange(4), groups))
    assert actual == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize('groups', [[0, 2], [1], [3], []])
def test_validation_metric_rejects_invalid_query_partition(groups):
    with pytest.raises(ValueError):
        recipe._make_ndcg_evaluator(np.array([0, 1]), np.asarray(groups))


@pytest.mark.parametrize('contents', ['', '9 qid:q 1:1\n', '1 qid:q 1:nan\n'])
def test_invalid_validation_fails_before_writing_a_model(tmp_path, contents):
    train, vali = _inputs(tmp_path)
    vali.write_text(contents)
    out = tmp_path / 'model.txt'
    with pytest.raises(ValueError):
        recipe.train(str(train), str(vali), str(out), seed=4)
    assert not out.exists()


def test_reader_can_expand_all_zero_sparse_validation_to_training_width(tmp_path):
    path = tmp_path / 'vali.txt'
    path.write_text('0 qid:a\n1 qid:a\n')
    X, y, groups = recipe._read_training_data(path, min_width=7)
    np.testing.assert_array_equal(X, np.zeros((2, 7), dtype=np.float32))
    np.testing.assert_array_equal(y, [0, 1])
    np.testing.assert_array_equal(groups, [2])


def test_transfer_reads_both_inputs_once_and_no_project_state(tmp_path, monkeypatch):
    train, vali = _inputs(tmp_path)
    # LightGBM is imported before this data-access guard; library loading is not
    # a benchmark data read. Only our recipe's input reads are in scope.
    original_open = builtins.open
    reads = []
    def guarded_open(path, mode='r', *args, **kwargs):
        if 'r' in mode:
            resolved = Path(path).resolve()
            assert resolved in {train.resolve(), vali.resolve()}, resolved
            reads.append(resolved)
        return original_open(path, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', guarded_open)
    out = tmp_path / 'model.txt'
    recipe.train(str(train), str(vali), str(out), seed=4)
    assert reads == [train.resolve(), vali.resolve()]
    monkeypatch.undo()  # Reloading the output is outside recipe.train's reads.
    booster = lgb.Booster(model_file=str(out))
    # The recipe adds within-query rank/min-max views; the schema records the raw width.
    from submission.query_features import infer_query_feature_mode
    assert infer_query_feature_mode(booster.feature_name()) == ('raw_rank_minmax', 7)
    assert booster.num_feature() == 21 and booster.num_trees() >= 1


def test_saved_recipe_model_is_byte_deterministic_and_inputs_are_unchanged(tmp_path):
    train, vali = _inputs(tmp_path)
    before = [train.read_bytes(), vali.read_bytes()]
    outputs = [tmp_path / 'one.txt', tmp_path / 'two.txt']
    for out in outputs:
        recipe.train(str(train), str(vali), str(out), seed=9)
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert [train.read_bytes(), vali.read_bytes()] == before


def test_recipe_aligns_train_and_validation_sparse_dimensions(tmp_path):
    train, vali = _inputs(tmp_path)
    # A column present only in validation must not break Dataset references or
    # leak its values into TRAIN. It becomes an all-zero TRAIN column.
    vali.write_text(vali.read_text().replace(' 7:', ' 11:'))
    out = tmp_path / 'model.txt'
    recipe.train(str(train), str(vali), str(out), seed=2)
    booster = lgb.Booster(model_file=str(out))
    from submission.query_features import infer_query_feature_mode
    assert infer_query_feature_mode(booster.feature_name()) == ('raw_rank_minmax', 11)
    assert np.isfinite(booster.predict(np.zeros((2, 33)), num_threads=1)).all()


@pytest.mark.parametrize('width', [3, 9])
def test_ranking_pads_implicit_zeros_and_ignores_columns_unseen_during_fit(tmp_path, width):
    rng = np.random.RandomState(1)
    X = rng.normal(size=(80, 7)); X[:, 3:] = 0
    y = np.tile(np.arange(4), 20)
    model = lgb.train({'objective':'lambdarank', 'num_leaves':7,
                      'min_data_in_leaf':2, 'num_threads':1, 'verbose':-1},
                     lgb.Dataset(X, label=y, group=[20]*4), num_boost_round=8)
    out = tmp_path/'model.txt'; model.save_model(str(out)); ranking.prepare(str(out))
    incoming = np.pad(X[:5, :3], ((0, 0), (0, width-3)))
    if width > 7:
        incoming[:, 7:] = 123
    ids = list('abcde')
    actual = ranking.rerank_with_ltr('q', ids, dict(zip(ids, incoming.tolist())), 5)
    expected = model.predict(X[:5], num_threads=1)
    order = np.argsort(-expected, kind='stable')
    assert [d for d, _ in actual] == [ids[i] for i in order]
    np.testing.assert_array_equal([s for _, s in actual], expected[order])
