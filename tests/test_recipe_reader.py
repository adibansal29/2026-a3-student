"""Independent parser contracts; training policy is covered by transfer tests."""
import numpy as np
import pytest

from submission import recipe


def test_reader_reads_once_and_handles_features_first_seen_in_last_row(tmp_path, monkeypatch):
    import builtins
    from pathlib import Path
    path = tmp_path/'train.txt'
    path.write_text('0 qid:a 1:1\n0 qid:b 1:2\n0 qid:a 9:3\n')
    original_open, reads = builtins.open, []
    def counted_open(target, *args, **kwargs):
        if Path(target) == path:
            reads.append(target)
        return original_open(target, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', counted_open)
    X, y, groups = recipe._read_training_data(path)
    assert len(reads) == 1
    assert X.shape == (3, 9)
    np.testing.assert_array_equal(X[:, 0], [1, 0, 2])
    np.testing.assert_array_equal(X[:, 8], [0, 3, 0])
    np.testing.assert_array_equal(y, [0, 0, 0])
    np.testing.assert_array_equal(groups, [2, 1])


def test_sparse_reader_groups_interleaved_queries_and_infers_dimension(tmp_path):
    path = tmp_path / 'train.txt'
    path.write_text('# comment\n2 qid:a 3:2 1:1 # doc\n\n0 qid:b 2:-3\n1 qid:a\n')
    X, y, groups = recipe._read_training_data(path)
    np.testing.assert_array_equal(X, [[1, 0, 2], [0, 0, 0], [0, -3, 0]])
    np.testing.assert_array_equal(y, [2, 1, 0])
    np.testing.assert_array_equal(groups, [2, 1])
    assert X.dtype == np.float32


@pytest.mark.parametrize('text', [
    '', '# only comment\n', '1 qid:a\n', '1.5 qid:a 1:0\n',
    '5 qid:a 1:0\n', '-1 qid:a 1:0\n', '1 x:a 1:0\n', '1 qid: 1:0\n',
    '1 qid:a 0:1\n', '1 qid:a -1:1\n', '1 qid:a 1.5:1\n',
    '1 qid:a 1:nan\n', '1 qid:a 1:inf\n', '1 qid:a 1:1e40\n',
    '1 qid:a 1:2 1:3\n', '1 qid:a 1:2 garbage\n', '1 qid:a 1 2\n',
])
def test_reader_rejects_malformed_data(tmp_path, text):
    path = tmp_path / 'bad.txt'
    path.write_text(text)
    with pytest.raises(ValueError):
        recipe._read_training_data(path)


def test_reader_matches_staff_grouping_and_preserves_input_bytes(tmp_path):
    from harness.feature_io import read_svmlight_ltr, stack
    rng = np.random.RandomState(8)
    source = tmp_path / 'train.txt'
    lines = []
    for q in range(8):
        for row in range(30):
            values = rng.normal(size=5)
            lines.append(f'{row % 3} qid:{q} ' + ' '.join(f'{j+1}:{v:.7f}' for j, v in enumerate(values)))
    source.write_text('\n'.join(lines) + '\n')
    before = source.read_bytes()
    X, y, q = stack(read_svmlight_ltr(str(source)))
    actual_X, actual_y, groups = recipe._read_training_data(source)
    np.testing.assert_array_equal(actual_X, X)
    np.testing.assert_array_equal(actual_y, y)
    np.testing.assert_array_equal(groups, recipe._group_sizes(q))
    assert source.read_bytes() == before
