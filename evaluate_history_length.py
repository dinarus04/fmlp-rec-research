"""Evaluate saved model on Beauty, stratified by observed test history length."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from evaluate_popularity_bias import ROOT, load_sequences, model_arguments, save_table, sha256
from models import FMLPRecModel


def metrics_for_ranked(top, targets):
    matches = top == targets[:, None]
    hits = matches.any(axis=1).astype(float)
    ndcg = (matches / np.log2(np.arange(2, top.shape[1] + 2))).sum(axis=1)
    return hits, ndcg


def bootstrap_mean_interval(values, rng, repetitions=2000):
    means = []
    for start in range(0, repetitions, 50):
        n = min(50, repetitions - start)
        indices = rng.integers(0, len(values), size=(n, len(values)))
        means.extend(values[indices].mean(axis=1))
    return np.quantile(means, [.025, .975])


def evaluate(model, device, sequences, samples, batch_size):
    n = len(sequences)
    result = {key: np.zeros(n) for key in ('full_hit10', 'full_ndcg10', 'sampled_hit10', 'sampled_ndcg10')}
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            block = sequences[start:start + batch_size]
            batch = len(block)
            tokens = np.zeros((batch, model.args.max_seq_length), dtype=np.int64)
            for i, seq in enumerate(block):
                hist = seq[:-1][-model.args.max_seq_length:]
                tokens[i, -len(hist):] = hist
            features = model(torch.from_numpy(tokens).to(device))[:, -1, :]
            scores = features @ model.item_embeddings.weight.T
            candidates = torch.as_tensor(np.asarray([[s[-1], *neg] for s, neg in zip(block, samples[start:start + batch])]), device=device)
            sampled_scores = scores.gather(1, candidates).cpu().numpy()
            rank = (-sampled_scores).argsort().argsort()[:, 0]
            result['sampled_hit10'][start:start + batch] = rank < 10
            result['sampled_ndcg10'][start:start + batch] = np.where(rank < 10, 1 / np.log2(rank + 2), 0)
            scores[:, 0] = -torch.inf
            rows, cols = [], []
            for i, seq in enumerate(block):
                rows.extend([i] * len(seq[:-1]))
                cols.extend(seq[:-1])
            scores[torch.as_tensor(rows, device=device), torch.as_tensor(cols, device=device)] = -torch.inf
            top = scores.topk(10, dim=1).indices.cpu().numpy()
            hits, ndcg = metrics_for_ranked(top, np.asarray([s[-1] for s in block]))
            result['full_hit10'][start:start + batch] = hits
            result['full_ndcg10'][start:start + batch] = ndcg
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', default=str(ROOT / 'output' / 'fmlp_metrics_full.json'))
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--output_root', type=Path, default=ROOT / 'experiments')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    data = ROOT / 'data' / 'Beauty.txt'
    samples_file = ROOT / 'data' / 'Beauty_sample.txt'
    ids, sequences = load_sequences(data)
    sample_ids, samples = load_sequences(samples_file)
    if ids != sample_ids or any(len(row) != 99 for row in samples):
        raise ValueError('Sample IDs or sample counts do not match')
    if any(s[-1] in s[:-1] for s in sequences):
        raise ValueError('A test target appears in prior history; repeat-aware ranking is required')
    run = json.loads(Path(args.metrics).read_text())
    checkpoint = (ROOT / run['checkpoint']).resolve()
    settings = model_arguments(checkpoint, run)
    if settings.item_size != 1 + max(max(s) for s in sequences):
        raise ValueError('Model item count and dataset do not match')
    model = FMLPRecModel(settings)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.to(args.device)
    print(f'Evaluating {run["model"]} on {args.device}; users={len(ids)}', flush=True)
    result = evaluate(model, args.device, sequences, samples, args.batch_size)
    for metric, saved in [('sampled_hit10', 'HIT@10'), ('sampled_ndcg10', 'NDCG@10')]:
        if abs(result[metric].mean() - run['test_metrics'][saved]) > .0002:
            raise RuntimeError(f'{metric} does not match the saved checkpoint result')
    lengths = np.asarray([len(s)-1 for s in sequences])
    groups = [('4-5', (lengths >= 4) & (lengths <= 5)), ('6-10', (lengths >= 6) & (lengths <= 10)),
              ('11-20', (lengths >= 11) & (lengths <= 20)), ('21-49', (lengths >= 21) & (lengths <= 49)),
              ('50+', lengths >= 50), ('21+', lengths >= 21), ('all', np.ones(len(ids), dtype=bool))]
    if sum(mask.sum() for _, mask in groups[:5]) != len(ids):
        raise ValueError('History bins do not cover all users')
    summary = []
    rng = np.random.default_rng(42)
    for label, mask in groups:
        if not mask.any():
            continue
        row = {'history_group': label, 'users': int(mask.sum()), 'user_share': float(mask.mean()),
               'mean_history_length': float(lengths[mask].mean()),
               'mean_padding_fraction': float((1 - np.minimum(lengths[mask], settings.max_seq_length) / settings.max_seq_length).mean())}
        row.update({name: float(values[mask].mean()) for name, values in result.items()})
        lo, hi = bootstrap_mean_interval(result['full_ndcg10'][mask], rng)
        row['full_ndcg10_bootstrap95_low'] = float(lo)
        row['full_ndcg10_bootstrap95_high'] = float(hi)
        summary.append(row)
    out = args.output_root.resolve() / ('history-length-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True)
    save_table(out / 'summary.csv', summary)
    save_table(out / 'per_user.csv', [{'user_id': uid, 'history_length': int(length),
        'used_length': min(int(length), settings.max_seq_length),
        **{name: float(values[i]) for name, values in result.items()}}
        for i, (uid, length) in enumerate(zip(ids, lengths))])
    metadata = {'model': run['model'], 'seed': run['seed'], 'checkpoint': str(checkpoint),
                'metrics_file': str(Path(args.metrics).resolve()), 'device': args.device,
                'data_sha256': {p.name: sha256(p) for p in (data, samples_file)},
                'history_length': 'number of prior interactions before test item, prior to model truncation',
                'input_length': settings.max_seq_length, 'test_target': 'last item',
                'sampled': 'one test target plus the 99 existing negative candidates',
                'full': 'all real item IDs except all previous interactions; target never repeats in this dataset',
                'uncertainty': '95% percentile bootstrap over users in each group, 2000 resamples, seed 42, conditional on this checkpoint and test set',
                'overlapping_groups': '21+ overlaps 21-49 and 50+; all overlaps every group'}
    (out / 'protocol.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Results: {out / "summary.csv"}', flush=True)
    for row in summary:
        print(f"{row['history_group']:>5} n={row['users']:>5}  full NDCG@10={row['full_ndcg10']:.4f}  sampled NDCG@10={row['sampled_ndcg10']:.4f}")


if __name__ == '__main__':
    main()
