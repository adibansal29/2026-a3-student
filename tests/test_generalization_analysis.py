"""Independent checks for paired query analysis and immutable OOF provenance."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def analysis():
    path = Path(__file__).resolve().parents[1] / 'scripts/analyze_generalization.py'
    assert path.is_file(), 'Part 9 analysis is not implemented'
    spec = importlib.util.spec_from_file_location('generalization', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(value, docs=10):
    return {'ndcg@10': value, 'map@10': value / 2, 'num_candidates': docs}


def test_oof_assembly_keeps_queries_and_rejects_accidental_fold_weighting():
    result = analysis().collect_oof([['a'], ['b', 'c']], [
        {'fold': 1, 'per_query': {'b': row(0), 'c': row(.5)}},
        {'fold': 0, 'per_query': {'a': row(1)}}])
    assert list(result) == ['a', 'b', 'c']
    measured = analysis().paired_summary(result, result)
    assert measured['reference_mean'] == .5  # Fold-mean averaging would give .625.
    assert measured['queries'] == 3


@pytest.mark.parametrize('folds,reports', [
    ([['a'], ['b']], [{'fold': 0, 'per_query': {'a': row(.5)}}]),
    ([['a'], ['b']], [{'fold': 0, 'per_query': {'a': row(.5)}}, {'fold': 0, 'per_query': {'b': row(.5)}}]),
    ([['a'], ['b']], [{'fold': 0, 'per_query': {'b': row(.5)}}, {'fold': 1, 'per_query': {'a': row(.5)}}]),
    ([['a'], ['a']], [{'fold': 0, 'per_query': {'a': row(.5)}}, {'fold': 1, 'per_query': {'a': row(.5)}}]),
])
def test_oof_rejects_missing_repeated_or_wrong_validation_queries(folds, reports):
    with pytest.raises(ValueError):
        analysis().collect_oof(folds, reports)


def test_paired_changes_count_losses_and_ties_without_dropping_zero_queries():
    first = {'a': row(1), 'b': row(.5), 'c': row(0)}
    second = {'a': row(.5), 'b': row(1), 'c': row(0)}
    summary = analysis().paired_summary(first, second)
    assert (summary['wins'], summary['losses'], summary['ties']) == (1, 1, 1)
    assert summary['mean_delta'] == 0
    assert summary['delta_sample_sd'] == .5
    assert summary['delta_standard_error'] == pytest.approx(.2886751345948129)
    assert summary['worst_decile_mean_delta'] == -.5


@pytest.mark.parametrize('first,second', [
    ({}, {}), ({'a': row(.5)}, {'b': row(.5)}),
    ({'a': row(.5)}, {'a': row(float('nan'))}),
    ({'a': row(.5)}, {'a': row(1.1)}),
    ({'a': row(.5, 10)}, {'a': row(.5, 11)}),
])
def test_paired_comparison_rejects_unaligned_or_invalid_metrics(first, second):
    with pytest.raises(ValueError):
        analysis().paired_summary(first, second)


def test_query_profiles_use_graded_labels_and_keep_zero_relevance_queries():
    profile = analysis().query_profile(np.array([0, 3, 0, 1]))
    assert profile['num_candidates'] == 4
    assert profile['num_relevant'] == 2
    assert profile['positive_fraction'] == .5
    assert profile['num_grade3plus'] == 1
    assert profile['ideal_dcg@10'] == pytest.approx(7.630929753571458)
    assert analysis().query_profile(np.array([0, 0]))['ideal_dcg@10'] == 0
    with pytest.raises(ValueError):
        analysis().query_profile(np.array([0, .5]))


def test_bucket_means_are_query_macro_and_empty_buckets_are_omitted():
    module = analysis()
    reference = {'a': row(0, 10), 'b': row(.5, 100), 'c': row(1, 250)}
    candidate = {'a': row(.5, 10), 'b': row(1, 100), 'c': row(.5, 250)}
    profiles = {q: {'num_candidates': r['num_candidates'], 'positive_fraction': .1,
                    'num_relevant': 1} for q, r in reference.items()}
    result = module.bucket_comparisons(reference, candidate, profiles)
    assert set(result['candidate_count']) == {'1-50', '51-100', '201+'}
    assert result['candidate_count']['201+']['mean_delta'] == -.5
    assert result['positive_fraction']['5-20%']['queries'] == 3
    assert result['positive_fraction']['5-20%']['mean_delta'] == pytest.approx(1 / 6)


def test_gain_concentration_labels_fields_and_does_not_claim_causality():
    result = analysis().feature_concentration([8., 1., 1.], ['bm25:body', 'bm25:title', 'pagerank'])
    assert result['top1_share'] == .8
    assert result['top3_share'] == 1
    assert result['effective_features_inverse_hhi'] == pytest.approx(1.5151515151515151)
    assert result['field_shares'] == {'body': .8, 'title': .1, 'single_features': .1}
    assert result['top_features'][0]['name'] == 'bm25:body'
    with pytest.raises(ValueError):
        analysis().feature_concentration([1, -1], ['a', 'b'])


def test_case_selection_is_deterministic_and_separates_improvements_and_losses():
    reference = {q: row(.5) for q in ['d', 'b', 'c', 'a']}
    candidate = {'a': row(0), 'b': row(0), 'c': row(1), 'd': row(.5)}
    result = analysis().select_cases(reference, candidate, limit=2)
    assert [r['qid'] for r in result['losses']] == ['a', 'b']
    assert [r['qid'] for r in result['improvements']] == ['c']


def test_case_rankings_expose_missed_high_grades_and_use_staff_metrics():
    result = analysis().ranking_details([0, 3, 1], [.8, .2, .5], limit=2)
    assert [r['row'] for r in result['top']] == [0, 2]
    assert [r['label'] for r in result['top']] == [0, 1]
    assert result['missed_grade3plus'] == 1
    assert result['ndcg@2'] == pytest.approx(.082680587384)
    assert result['map@2'] == .25


def test_case_rankings_preserve_source_order_for_ties():
    assert [r['row'] for r in analysis().ranking_details([0, 3, 1], [0, 0, 0], limit=2)['top']] == [0, 1]


@pytest.mark.parametrize('labels,scores', [([0, 1], [0]), ([0, 1], [0, float('nan')]), ([], [])])
def test_case_rankings_reject_invalid_or_unaligned_inputs(labels, scores):
    with pytest.raises(ValueError):
        analysis().ranking_details(labels, scores)


def fixture_config(folder):
    def write(name, value):
        path = folder / name
        path.write_text(json.dumps(value))
        return str(path), hashlib.sha256(path.read_bytes()).hexdigest()
    folds_path, folds_sha = write('folds.json', {'folds': [['a'], ['b']]})
    models = []
    for name, scores in [('baseline', [.25, .5]), ('candidate', [.5, .75])]:
        sources = []
        for fold, (qid, value) in enumerate(zip(['a', 'b'], scores)):
            per_path, per_sha = write(f'{name}-{fold}-queries.json', {'100': {qid: row(value)}})
            meta_path, meta_sha = write(f'{name}-{fold}-metrics.json',
                {'fold': fold, 'early_stopping': False, 'params': {'num_leaves': 15},
                 'curve': [{'trees': 100, 'train': {'ndcg@10': .9, 'map@10': .4},
                            'validation': {'ndcg@10': value, 'map@10': value / 2}}]})
            sources.append({'fold': fold, 'metrics': meta_path, 'metrics_sha256': meta_sha,
                            'per_query': per_path, 'per_query_sha256': per_sha})
        models.append({'id': name, 'trees': 100, 'sources': sources})
    return {'folds': folds_path, 'folds_sha256': folds_sha, 'reference': 'baseline', 'models': models}


def test_real_analysis_outputs_paired_macro_metrics_and_refuses_overwrite(tmp_path):
    config = fixture_config(tmp_path)
    report = analysis().analyze(config, root=tmp_path, out=tmp_path / 'result')
    assert report['comparisons']['candidate']['mean_delta'] == .25
    assert report['models']['baseline']['query_macro']['ndcg@10'] == .375
    assert report['models']['candidate']['query_macro']['ndcg@10'] == .625
    assert (tmp_path / 'result/query-comparisons.csv').is_file()
    with pytest.raises(FileExistsError):
        analysis().analyze(config, root=tmp_path, out=tmp_path / 'result')


def test_changed_source_is_rejected_before_analysis_output_is_created(tmp_path):
    config = fixture_config(tmp_path)
    Path(config['models'][0]['sources'][0]['per_query']).write_text('{}')
    with pytest.raises(ValueError, match='checksum'):
        analysis().analyze(config, root=tmp_path, out=tmp_path / 'result')
    assert not (tmp_path / 'result').exists()


def test_stale_fold_aggregate_cannot_hide_wrong_per_query_results(tmp_path):
    config = fixture_config(tmp_path)
    source = config['models'][1]['sources'][0]
    p = Path(source['metrics']); value = json.loads(p.read_text())
    value['curve'][0]['validation']['ndcg@10'] = .9
    p.write_text(json.dumps(value)); source['metrics_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='aggregate'):
        analysis().analyze(config, root=tmp_path, out=tmp_path / 'result')
