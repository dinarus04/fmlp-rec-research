"""Train FMLP-Rec for a fixed number of epochs on three independent seeds."""
import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T_CRITICAL_95_DF2 = 4.302652729911275


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs=3, default=[42, 43, 44])
    parser.add_argument('--data_dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output_root', type=Path, default=ROOT / 'experiments')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be at least 1')
    if len(set(args.seeds)) != 3:
        parser.error('three distinct seeds are required')
    data_dir = args.data_dir.resolve()
    data_hashes = {name: sha256(data_dir / name) for name in ('Beauty.txt', 'Beauty_sample.txt')}
    run_dir = args.output_root.resolve() / ('fmlp-seeds-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    run_dir.mkdir(parents=True)
    metadata = {'data_name': 'Beauty', 'device': args.device, 'epochs': args.epochs,
                'seeds': args.seeds, 'checkpoint_selection': 'best validation MRR',
                'test_candidates': 'one positive and 99 sampled negatives',
                'data_sha256': data_hashes, 'python': sys.version, 'platform': platform.platform()}
    (run_dir / 'settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    runs = []
    print(f'Results directory: {run_dir}', flush=True)
    for seed in args.seeds:
        metrics_path = run_dir / f'seed_{seed}.json'
        command = [sys.executable, str(ROOT / 'main.py'), '--data_name', 'Beauty',
                   '--data_dir', str(data_dir) + '/', '--output_dir', str(run_dir),
                   '--device', args.device, '--epochs', str(args.epochs), '--seed', str(seed),
                   '--fixed_epochs', '--no_save_model', '--metrics_file', str(metrics_path)]
        print(f'\n=== Seed {seed}: {args.epochs} epochs ===', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        result = json.loads(metrics_path.read_text(encoding='utf-8'))
        if result['checkpoint'] is not None or len(result['epochs']) != args.epochs:
            raise RuntimeError(f'Unexpected checkpoint or epoch count for seed {seed}')
        runs.append(result)

    metric_names = list(runs[0]['test_metrics'])
    if any(set(run['test_metrics']) != set(metric_names) for run in runs):
        raise RuntimeError('Metric names differ between runs')
    rows = []
    for metric in metric_names:
        values = [run['test_metrics'][metric] for run in runs]
        avg = statistics.mean(values)
        std = statistics.stdev(values)
        standard_error = std / math.sqrt(len(values))
        margin = T_CRITICAL_95_DF2 * standard_error
        rows.append({'metric': metric, **{f'seed_{seed}': value for seed, value in zip(args.seeds, values)},
                     'mean': avg, 'std_sample': std, 'standard_error': standard_error,
                     'ci95_low': avg - margin, 'ci95_high': avg + margin})

    with (run_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / 'summary.json').write_text(json.dumps({'method': 'sample std; Student t 95% interval, df=2',
                                                      'runs': args.seeds, 'metrics': rows}, indent=2), encoding='utf-8')
    print('\nTest metrics over three seeds (sample standard deviation):')
    for row in rows:
        print(f"{row['metric']:10s} {row['mean']:.4f} ± {row['std_sample']:.4f}")
    print(f'\nResults: {run_dir / "summary.csv"}')


if __name__ == '__main__':
    main()
