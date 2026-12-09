"""Run independent, equally configured FMLP-Rec and SASRec experiments."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'experiment.json'))
    parser.add_argument('--mode', choices=['benchmark', 'convergence'], required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    settings = config['modes'][args.mode]
    data_dir = (ROOT / config['data_dir']).resolve()
    output_root = (ROOT / config['output_root']).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / (datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '-' + args.mode)
    run_dir.mkdir()
    data_name = config['data_name']
    data_hashes = {name: sha256(data_dir / name) for name in (data_name + '.txt', data_name + '_sample.txt')}
    (run_dir / 'config.json').write_text(json.dumps(config, indent=2))
    (run_dir / 'environment.json').write_text(json.dumps({'python': sys.version, 'platform': platform.platform(),
                                                           'data_sha256': data_hashes}, indent=2))
    rows = []
    for seed in config['seeds']:
        for model in config['models']:
            if model not in ('FMLPRec', 'SASRec'):
                raise ValueError(f'Unknown model: {model}')
            model_dir = run_dir / f'{model}-seed-{seed}'
            model_dir.mkdir()
            metrics = model_dir / 'metrics.json'
            cmd = [sys.executable, str(ROOT / 'main.py'), '--data_name', data_name,
                   '--data_dir', str(data_dir) + '/', '--output_dir', str(model_dir),
                   '--device', config['device'], '--seed', str(seed), '--epochs', str(settings['epochs']),
                   '--metrics_file', str(metrics)]
            for key, value in config['common'].items():
                cmd.extend(['--' + key, str(value)])
            if model == 'SASRec':
                cmd.append('--no_filters')
            if settings['fixed_epochs']:
                cmd.append('--fixed_epochs')
            if config.get('measure_memory', False):
                cmd.append('--measure_memory')
            print(f'\nRunning {model}, seed {seed}: {model_dir}', flush=True)
            with (model_dir / 'console.log').open('w') as log:
                try:
                    subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError:
                    print(f'Run failed; see {model_dir / "console.log"}', file=sys.stderr, flush=True)
                    raise
            result = json.loads(metrics.read_text())
            epochs = result['epochs']
            rows.append({'model': model, 'seed': seed, 'device': result['device'],
                         'parameters': result['parameters'], 'epochs_completed': len(epochs),
                         'best_epoch': result['best_epoch'],
                         'train_seconds_total': sum(e['train_seconds'] for e in epochs),
                         'train_seconds_mean': mean(e['train_seconds'] for e in epochs),
                         'train_seconds_mean_excluding_first': mean(e['train_seconds'] for e in epochs[1:]) if len(epochs) > 1 else '',
                         'validation_seconds_total': sum(e['validation_seconds'] for e in epochs),
                         'train_validation_seconds_to_best': sum(e['train_seconds'] + e['validation_seconds'] for e in epochs[:result['best_epoch']]),
                         'test_seconds': result['test_seconds'], **result['test_metrics']})
            if config.get('measure_memory', False):
                for key in ('tensor_allocated', 'driver_allocated'):
                    rows[-1]['mps_sampled_max_' + key + '_bytes'] = max(
                        e['mps_memory_sampled_max_bytes'][key] for e in epochs)
            with (run_dir / 'summary.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f"Finished: {len(epochs)} epochs; HIT@10={result['test_metrics']['HIT@10']:.4f}", flush=True)
    print(f'\nResults: {run_dir}', flush=True)


if __name__ == '__main__':
    main()
