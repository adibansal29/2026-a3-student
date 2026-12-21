"""Fixed equal average of single-hidden-layer scorers as one ordinary MLP.

All weights come from the relevance-trained parents. There is no additional
optimization or fitted combination weight. The result uses the staff format.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from harness.neural import MAX_WIDTH, ScoringNetwork, load_scorer, make_scorer, save_scorer
from harness.preprocessing import Standardizer


def merge_single_hidden(parents, standardizers):
    if len(parents) < 2 or len(standardizers) != len(parents):
        raise ValueError('at least two parents with matching standardizers are required')
    if any(len(parent.hidden_sizes) != 1 for parent in parents):
        raise ValueError('only single-hidden-layer parents can be merged here')
    width = sum(parent.hidden_sizes[0] for parent in parents)
    dimension = parents[0].net[0].in_features
    if width > MAX_WIDTH or any(parent.net[0].in_features != dimension for parent in parents):
        raise ValueError('incompatible feature dimensions or merged width exceeds staff bound')
    reference = standardizers[0]
    for standard in standardizers:
        if (standard.mean is None or standard.std is None
                or np.shape(standard.mean) != (dimension,) or np.shape(standard.std) != (dimension,)
                or not np.isfinite(standard.mean).all() or not np.isfinite(standard.std).all()
                or np.any(standard.std <= 0)
                or not np.array_equal(reference.mean, standard.mean)
                or not np.array_equal(reference.std, standard.std)):
            raise ValueError('parents must use identical finite TRAIN standardizers')
    if any(not torch.isfinite(parameter).all() for parent in parents for parameter in parent.parameters()):
        raise ValueError('parent parameters must be finite')
    merged = ScoringNetwork(dimension, width)
    with torch.no_grad():
        merged.net[0].weight.copy_(torch.cat([parent.net[0].weight for parent in parents], dim=0))
        merged.net[0].bias.copy_(torch.cat([parent.net[0].bias for parent in parents]))
        merged.net[2].weight.copy_(torch.cat([parent.net[2].weight for parent in parents], dim=1)/len(parents))
        merged.net[2].bias.copy_(torch.stack([parent.net[2].bias for parent in parents]).mean(dim=0))
    merged.eval()
    return merged, Standardizer(reference.mean.copy(), reference.std.copy())


def evaluate_merge(parent_paths, data_config_path, out_dir):
    from scripts.baseline_utils import batched_predict, cache_split, evaluate_scores, file_sha256
    from scripts.run_baselines import process_memory
    started = time.perf_counter()
    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    parents, standards = [], []
    for path in parent_paths:
        blob = torch.load(path, map_location='cpu', weights_only=True)
        parent = ScoringNetwork(blob['config']['n_features'], blob['config']['hidden'])
        parent.load_state_dict(blob['state_dict'], strict=True)
        parents.append(parent)
        standards.append(Standardizer.from_dict(blob['standardizer']))
    merged, standard = merge_single_hidden(parents, standards)
    artifact = out_dir/'pairwise_model.pt'
    save_scorer(str(artifact), merged, standard)
    scorer = load_scorer(str(artifact))
    parent_scorers = [load_scorer(str(path)) for path in parent_paths]
    data_config = json.loads(Path(data_config_path).read_text(encoding='utf-8'))
    report = {'status':'complete', 'kind':'pairwise', 'best_epoch':None, 'history':[],
              'params':{'hidden':merged.hidden_sizes,'combination_weights':[1/len(parents)]*len(parents),
                        'construction':'algebraic equal average of relevance-trained parents',
                        'new_optimization_steps':0}, 'reload_matches':True,
              'parents':[{'path':str(Path(path).resolve()),'sha256':file_sha256(path)} for path in parent_paths]}
    for split in ['train','dev']:
        item = data_config['data'][split]
        X,y,qids = cache_split(ROOT/item['path'], ROOT/data_config['cache_dir']/split,
                              n_features=item['features'], expected_rows=item['rows'], expected_sha256=item['sha256'])
        scores = batched_predict(scorer, X, 1024)
        np.testing.assert_array_equal(scores, batched_predict(make_scorer(merged, standard), X, 1024))
        expected = np.zeros_like(scores)
        for parent_scorer in parent_scorers:
            expected += batched_predict(parent_scorer,X,1024)/len(parents)
        np.testing.assert_allclose(scores,expected,atol=1e-5,rtol=1e-5)
        report[split] = evaluate_scores(scores,y,qids)
        report[split+'_max_average_absolute_error'] = float(np.max(np.abs(scores-expected)))
        np.save(out_dir/f'{split}-scores.npy',scores,allow_pickle=False)
        print(f'{split}: {report[split]["aggregate"]}',flush=True)
    report.update(artifact={'path':str(artifact.resolve()),'sha256':file_sha256(artifact),
                            'size_bytes':artifact.stat().st_size}, total_seconds=time.perf_counter()-started,
                  memory=process_memory(), split_roles={'fit':'Parents fit only on TRAIN labels/statistics',
                  'dev':'Parent checkpoint selection and final candidate selection; fixed equal averaging',
                  'held_out':'not accessed'})
    (out_dir/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parents',nargs='+',required=True)
    parser.add_argument('--data-config',required=True)
    parser.add_argument('--out',required=True)
    args = parser.parse_args()
    evaluate_merge(args.parents,args.data_config,args.out)


if __name__ == '__main__':
    main()
