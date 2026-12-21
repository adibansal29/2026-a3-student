"""Reproduce paired, query-grouped generalization analysis from sealed CV outputs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _validate(rows):
    if not rows:
        raise ValueError('nonempty query metrics required')
    for row in rows.values():
        if type(row['num_candidates']) is not int or row['num_candidates'] < 1:
            raise ValueError('invalid candidate count')
        for metric in ['ndcg@10', 'map@10']:
            value = row[metric]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not -1e-12 <= value <= 1 + 1e-12:
                raise ValueError('invalid query metric')


def collect_oof(folds, reports):
    """Require one held-out record for every assigned query, exactly once."""
    ids = [str(q) for fold in folds for q in fold]
    if len(folds) < 2 or any(not f for f in folds) or len(set(ids)) != len(ids):
        raise ValueError('invalid query partition')
    if len(reports) != len(folds) or {r['fold'] for r in reports} != set(range(len(folds))):
        raise ValueError('exactly one report per fold is required')
    result = {}
    for report in reports:
        values = report['per_query']
        if set(values) != {str(q) for q in folds[report['fold']]}:
            raise ValueError('reported queries do not match the validation fold')
        _validate(values)
        result.update(values)
    return {qid: result[qid] for qid in sorted(result)}


def paired_summary(reference, candidate, metric='ndcg@10'):
    _validate(reference); _validate(candidate)
    if set(reference) != set(candidate) or any(reference[q]['num_candidates'] != candidate[q]['num_candidates'] for q in reference):
        raise ValueError('query metrics must be aligned')
    if metric not in ['ndcg@10', 'map@10']:
        raise ValueError('unknown metric')
    qids = sorted(reference)
    first = np.array([reference[q][metric] for q in qids])
    second = np.array([candidate[q][metric] for q in qids])
    delta = second - first
    sd = float(np.std(delta, ddof=1)) if len(delta) > 1 else None
    return {'queries': len(delta), 'reference_mean': float(np.mean(first)),
            'candidate_mean': float(np.mean(second)), 'mean_delta': float(np.mean(delta)),
            'delta_sample_sd': sd, 'delta_standard_error': sd / math.sqrt(len(delta)) if sd is not None else None,
            'wins': int(np.sum(delta > 1e-12)), 'losses': int(np.sum(delta < -1e-12)),
            'ties': int(np.sum(np.abs(delta) <= 1e-12)),
            'delta_quantiles': dict(zip(['p05', 'p50', 'p95'], np.quantile(delta, [.05, .5, .95]).tolist())),
            'worst_decile_mean_delta': float(np.mean(np.sort(delta)[:max(1, math.ceil(len(delta) / 10))])),
            'large_losses_ge_point1': int(np.sum(delta <= -.1)),
            'large_gains_ge_point1': int(np.sum(delta >= .1))}


def query_profile(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or not np.isfinite(labels).all() or np.any(labels != np.floor(labels)) or np.any((labels < 0) | (labels > 4)):
        raise ValueError('nonempty grade-0-to-4 query labels required')
    best = np.sort(labels)[::-1][:10]
    return {'num_candidates': len(labels), 'num_relevant': int(np.sum(labels > 0)),
            'positive_fraction': float(np.mean(labels > 0)), 'num_grade3plus': int(np.sum(labels >= 3)),
            'max_grade': int(np.max(labels)),
            'ideal_dcg@10': float(np.sum((np.exp2(best) - 1) / np.log2(np.arange(2, len(best) + 2))))}


def bucket_comparisons(reference, candidate, profiles):
    paired_summary(reference, candidate)
    if set(profiles) != set(reference):
        raise ValueError('query profiles must cover the comparison')
    groups = {'candidate_count': {}, 'positive_fraction': {}}
    for qid, profile in profiles.items():
        n = profile['num_candidates']; p = profile['positive_fraction']
        if n != reference[qid]['num_candidates'] or not 0 <= p <= 1:
            raise ValueError('invalid query profile')
        size = '1-50' if n <= 50 else '51-100' if n <= 100 else '101-200' if n <= 200 else '201+'
        density = 'zero' if profile['num_relevant'] == 0 else '<5%' if p < .05 else '5-20%' if p <= .2 else '>20%'
        for kind, label in [('candidate_count', size), ('positive_fraction', density)]:
            groups[kind].setdefault(label, []).append(qid)
    return {kind: {label: paired_summary({q: reference[q] for q in ids}, {q: candidate[q] for q in ids})
                   for label, ids in buckets.items()} for kind, buckets in groups.items()}


def feature_concentration(gains, names):
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 1 or len(gains) != len(names) or not len(gains) or not np.isfinite(gains).all() or np.any(gains < 0):
        raise ValueError('finite nonnegative gains and matching names required')
    total = float(np.sum(gains)); shares = gains / total if total else gains
    order = np.argsort(-shares, kind='stable'); fields = {}
    for name, share in zip(names, shares):
        field = name.rsplit(':', 1)[1] if ':' in name else 'single_features'
        fields[field] = fields.get(field, 0.) + float(share)
    hhi = float(np.sum(shares ** 2))
    return {'top1_share': float(shares[order[0]]), 'top3_share': float(np.sum(shares[order[:3]])),
            'top10_share': float(np.sum(shares[order[:10]])),
            'effective_features_inverse_hhi': 1 / hhi if hhi else None,
            'field_shares': fields,
            'top_features': [{'name': names[i], 'share': float(shares[i])} for i in order[:10]],
            'interpretation': 'Normalized training split gain; descriptive, not causal feature importance or hidden-test evidence'}


def select_cases(reference, candidate, limit=3):
    paired_summary(reference, candidate)
    if type(limit) is not int or limit < 1:
        raise ValueError('positive case count required')
    rows = [{'qid': q, 'reference_ndcg': reference[q]['ndcg@10'], 'candidate_ndcg': candidate[q]['ndcg@10'],
             'delta': candidate[q]['ndcg@10'] - reference[q]['ndcg@10'],
             'num_candidates': reference[q]['num_candidates']} for q in sorted(reference)]
    return {'losses': sorted([r for r in rows if r['delta'] < -1e-12], key=lambda r: (r['delta'], r['qid']))[:limit],
            'improvements': sorted([r for r in rows if r['delta'] > 1e-12], key=lambda r: (-r['delta'], r['qid']))[:limit]}


def ranking_details(labels, scores, limit=10):
    """Expose judged local-row rankings; never invent query text or document IDs."""
    from harness.metrics import ndcg_at_k, average_precision
    query_profile(labels)
    labels, scores = np.asarray(labels), np.asarray(scores)
    if scores.ndim != 1 or len(labels) != len(scores) or not np.isfinite(scores).all() or type(limit) is not int or limit < 1:
        raise ValueError('finite aligned query scores and positive cutoff required')
    order = np.argsort(-scores, kind='stable')[:limit]
    qrels = {str(i): int(value) for i, value in enumerate(labels)}
    ids = [str(i) for i in order]
    return {'cutoff': limit, 'top': [{'rank': rank, 'row': int(i), 'label': int(labels[i]), 'score': float(scores[i])}
                                    for rank, i in enumerate(order, 1)],
            f'ndcg@{limit}': float(ndcg_at_k(ids, qrels, k=limit)),
            f'map@{limit}': float(average_precision(ids, qrels)),
            'missed_grade3plus': int(np.sum(labels >= 3) - np.sum(labels[order] >= 3))}


def analyze(config, *, root, out):
    """Verify sealed per-fold evidence before creating any analysis output."""
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(out)
    provenance, cache = {}, {}
    def checked_json(name, expected):
        path = (root / name).resolve()
        if (str(path), expected) not in cache:
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f'source checksum mismatch: {name}')
            cache[(str(path), expected)] = json.loads(payload)
            provenance[str(path)] = expected
        return cache[(str(path), expected)]
    folds = checked_json(config['folds'], config['folds_sha256'])['folds']
    assembled, model_summaries = {}, {}
    for model in config['models']:
        name, trees = model['id'], model['trees']
        if name in assembled or type(trees) is not int or trees < 1:
            raise ValueError('unique models and positive fixed tree counts required')
        reports, curve, common_params = [], [], None
        for source in model['sources']:
            meta = checked_json(source['metrics'], source['metrics_sha256'])
            per_query = checked_json(source['per_query'], source['per_query_sha256'])[str(trees)]
            if meta['fold'] != source['fold'] or meta['early_stopping'] is not False:
                raise ValueError('fixed TRAIN validation fold required')
            if common_params is not None and meta['params'] != common_params:
                raise ValueError('fold parameters differ')
            common_params = meta['params']
            counts = [c for c in meta['curve'] if c['trees'] == trees]
            if len(counts) != 1:
                raise ValueError('missing or repeated fixed prefix')
            item = counts[0]
            _validate(per_query)
            for metric in ['ndcg@10', 'map@10']:
                value = sum(per_query[q][metric] for q in sorted(per_query)) / len(per_query)
                if not math.isclose(value, item['validation'][metric], abs_tol=2e-12, rel_tol=0):
                    raise ValueError('stored aggregate does not match query metrics')
            reports.append({'fold': source['fold'], 'per_query': per_query})
            curve.append({'fold': source['fold'], 'train': item['train'], 'validation': item['validation']})
        assembled[name] = collect_oof(folds, reports)
        train = np.array([c['train']['ndcg@10'] for c in curve])
        validation = np.array([c['validation']['ndcg@10'] for c in curve])
        model_summaries[name] = {'trees': trees, 'params': common_params, 'folds': sorted(curve, key=lambda c: c['fold']),
            'query_macro': {m: float(np.mean([r[m] for r in assembled[name].values()])) for m in ['ndcg@10', 'map@10']},
            'fold_validation_mean': float(np.mean(validation)), 'fold_validation_sample_sd': float(np.std(validation, ddof=1)),
            'fold_train_mean': float(np.mean(train)),
            'validation_train_ratio': float(np.mean(validation) / np.mean(train)) if np.mean(train) else None}
    if config['reference'] not in assembled:
        raise ValueError('reference model missing')
    reference = assembled[config['reference']]
    report = {'status': 'complete', 'reference': config['reference'], 'queries': len(reference), 'fold_count': len(folds),
              'models': model_summaries, 'comparisons': {}, 'map_comparisons': {}, 'cases': {},
              'source_sha256': provenance,
              'limitations': 'Paired descriptive analysis on adaptive TRAIN-CV candidates. '
                             'Query standard errors are conditional descriptive statistics, not unbiased '
                             'model-selection confidence intervals. No hidden data or test reconstruction.'}
    for name, values in assembled.items():
        report['comparisons'][name] = paired_summary(reference, values)
        report['map_comparisons'][name] = paired_summary(reference, values, metric='map@10')
        report['cases'][name] = select_cases(reference, values)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with (out / 'query-comparisons.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'qid', 'num_candidates', 'reference_ndcg', 'candidate_ndcg', 'delta_ndcg', 'reference_map', 'candidate_map'])
        for name, values in assembled.items():
            for q in sorted(values):
                a, b = reference[q], values[q]
                writer.writerow([name, q, b['num_candidates'], a['ndcg@10'], b['ndcg@10'], b['ndcg@10'] - a['ndcg@10'], a['map@10'], b['map@10']])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--root', default='.')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    report = analyze(json.loads(Path(args.config).read_text()), root=args.root, out=args.out)
    print(json.dumps({'status': report['status'], 'queries': report['queries'], 'models': len(report['models'])}))


if __name__ == '__main__':
    main()
