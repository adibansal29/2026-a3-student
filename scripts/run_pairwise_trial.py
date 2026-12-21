"""One isolated pairwise trial using only checked released TRAIN/DEV inputs."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.baseline_utils import cache_split
from scripts.run_baselines import process_memory, run_learned_baseline


def run_trial(data_config_path, out_dir, options, *, root=ROOT):
    started = time.perf_counter()
    root, out_dir = Path(root), Path(out_dir)
    data_config = json.loads(Path(data_config_path).read_text(encoding='utf-8'))
    datasets = {}
    for split in ['train', 'dev']:
        item = data_config['data'][split]
        datasets[split] = cache_split(root/item['path'], root/data_config['cache_dir']/split,
                                     n_features=item['features'], expected_rows=item['rows'],
                                     expected_sha256=item['sha256'])
        print(f'{split}: {len(datasets[split][0]):,} checked rows', flush=True)
    if set(datasets['train'][2]).intersection(datasets['dev'][2]):
        raise ValueError('TRAIN/DEV queries overlap')
    report = run_learned_baseline('pairwise', datasets['train'], datasets['dev'], out_dir, options)
    report.update(status='complete', elapsed_seconds=time.perf_counter()-started, memory=process_memory(),
                  split_roles={'fit':'TRAIN relevance labels only; TRAIN-only standardizer',
                               'dev':'checkpoint, early stopping and configuration selection',
                               'held_out':'not accessed'})
    (out_dir/'history.json').write_text(json.dumps(report['history'], indent=2)+'\n', encoding='utf-8')
    (out_dir/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f"DEV {report['dev']['aggregate']}; memory={report['memory']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-config', required=True)
    parser.add_argument('--options', required=True, help='JSON object with seed and neural settings')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run_trial(args.data_config, args.out, json.loads(args.options))


if __name__ == '__main__':
    main()
