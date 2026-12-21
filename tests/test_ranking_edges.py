"""Submission lifecycle and empty-limit cases beyond the staff's basic checks."""
from pathlib import Path

import pytest

from submission import ranking


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('k', [-3, -1, 0])
def test_ltr_nonpositive_limit_returns_no_results_without_reading_features(k):
    ranking.prepare(str(ROOT/'submission/model.txt'))
    assert ranking.rerank_with_ltr('q',['a','b'],{},k) == []


@pytest.mark.parametrize('failure', ['missing','corrupt'])
def test_failed_prepare_invalidates_a_previously_loaded_model(tmp_path,failure):
    ranking.prepare(str(ROOT/'submission/model.txt'))
    path=tmp_path/'invalid.txt'
    if failure=='corrupt':
        path.write_text('not a LightGBM model\n')
    with pytest.raises(Exception):
        ranking.prepare(str(path))
    with pytest.raises(RuntimeError,match='prepare'):
        ranking.rerank_with_ltr('q',['a'],{'a':[0.0]*136},1)
