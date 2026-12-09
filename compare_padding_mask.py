"""Paired inference: original vs padding masked only before each FFT."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from evaluate_history_length import bootstrap_mean_interval, metrics_for_ranked
from evaluate_popularity_bias import ROOT, load_sequences, model_arguments, save_table, sha256, training_popularity
from evaluate_popularity_extended import item_buckets
from models import FMLPRecModel

DEFAULT_MODELS = ['output/fmlp_metrics_full.json', 'output/chebyshev1_order4_cutoff03_ripple1.json']


def get_rankings(scores, block, samples, device):
    b = len(block)
    candidates = torch.as_tensor(np.asarray([[s[-1], *neg] for s, neg in zip(block, samples)]), device=device)
    sampled_scores = scores.gather(1, candidates).cpu().numpy()
    rank = (-sampled_scores).argsort().argsort()[:, 0]
    sampled_hit = (rank < 10).astype(float)
    sampled_ndcg = np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    scores[:, 0] = -torch.inf
    rows, cols = [], []
    for i, seq in enumerate(block):
        rows.extend([i] * len(seq[:-1]))
        cols.extend(seq[:-1])
    scores[torch.as_tensor(rows, device=device), torch.as_tensor(cols, device=device)] = -torch.inf
    top = scores.topk(10, dim=1).indices.cpu().numpy()
    full_hit, full_ndcg = metrics_for_ranked(top, np.asarray([s[-1] for s in block]))
    return top, sampled_hit, sampled_ndcg, full_hit, full_ndcg


def compare(model, device, sequences, samples, counts, groups, batch_size):
    n = len(sequences)
    keys = ('sampled_hit', 'sampled_ndcg', 'full_hit', 'full_ndcg', 'arp', 'tail20_share', 'tail80_share')
    values = {f'{key}_{variant}': np.empty(n, dtype=np.float64) for key in keys for variant in ('original', 'masked')}
    values.update({key: np.empty(n, dtype=np.float64) for key in ('top10_overlap', 'top1_changed', 'relative_representation_change')})
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            block = sequences[start:start + batch_size]
            batch = len(block)
            tokens = np.zeros((batch, model.args.max_seq_length), dtype=np.int64)
            for i, seq in enumerate(block):
                hist = seq[:-1][-model.args.max_seq_length:]
                tokens[i, -len(hist):] = hist
            data = torch.from_numpy(tokens).to(device)
            representations = [model(data, mask_padding_before_fft=mask)[:, -1, :] for mask in (False, True)]
            relative = (representations[1] - representations[0]).norm(dim=1) / representations[0].norm(dim=1).clamp_min(1e-12)
            values['relative_representation_change'][start:start+batch] = relative.cpu().numpy()
            tops = []
            for variant, representation in zip(('original', 'masked'), representations):
                scores = representation @ model.item_embeddings.weight.T
                top, sampled_hit, sampled_ndcg, full_hit, full_ndcg = get_rankings(scores, block, samples[start:start+batch], device)
                for key, arr in [('sampled_hit', sampled_hit), ('sampled_ndcg', sampled_ndcg), ('full_hit', full_hit), ('full_ndcg', full_ndcg),
                                 ('arp', counts[top].mean(axis=1)), ('tail20_share', (groups[top] == 2).mean(axis=1)),
                                 ('tail80_share', (groups[top] != 0).mean(axis=1))]:
                    values[f'{key}_{variant}'][start:start+batch] = arr
                tops.append(top)
            values['top10_overlap'][start:start+batch] = (tops[0][:, :, None] == tops[1][:, None, :]).any(axis=2).mean(axis=1)
            values['top1_changed'][start:start+batch] = tops[0][:, 0] != tops[1][:, 0]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', nargs='+', default=DEFAULT_MODELS)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--output_root', type=Path, default=ROOT / 'experiments')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS unavailable')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    data = ROOT / 'data' / 'Beauty.txt'
    sample_file = ROOT / 'data' / 'Beauty_sample.txt'
    ids, sequences = load_sequences(data)
    sample_ids, samples = load_sequences(sample_file)
    if ids != sample_ids or any(len(row) != 99 for row in samples):
        raise ValueError('Sample IDs or counts do not match')
    if any(s[-1] in s[:-1] for s in sequences):
        raise ValueError('A test target appears in prior history; repeat-aware ranking required')
    item_count = max(max(s) for s in sequences)
    counts, _ = training_popularity(sequences, item_count, .2)
    item_groups = item_buckets(counts)
    lengths = np.asarray([len(s)-1 for s in sequences])
    buckets = [('4-5', (lengths >= 4) & (lengths <= 5)), ('6-10', (lengths >= 6) & (lengths <= 10)),
               ('11-20', (lengths >= 11) & (lengths <= 20)), ('21-49', (lengths >= 21) & (lengths <= 49)),
               ('50+', lengths >= 50), ('21+', lengths >= 21), ('all', np.ones(len(ids), dtype=bool))]
    if sum(mask.sum() for _, mask in buckets[:5]) != len(ids):
        raise ValueError('History bins do not cover all users')
    out = args.output_root.resolve() / ('padding-mask-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True)
    meta = {'data_sha256': {p.name: sha256(p) for p in (data, sample_file)},
            'device': args.device, 'users': len(ids), 'metrics_files': args.metrics,
            'intervention': 'Each FMLP block zeroes representations at pad positions immediately before FFT; residual input and LayerNorm remain unchanged; trained weights unchanged',
            'evaluation': 'paired same user, checkpoint, candidates and split; full catalog excludes padding and complete prior user history',
            'sampled': 'one positive and fixed 99 negatives, identical for both variants',
            'popularity': 'training counts excluding each user final two interactions; tail20 is least popular 20% of items, ties by item ID; tail80 is outside head20',
            'bootstrap': 'paired users within each length group; 2000 percentile resamples; seed 42; conditional on checkpoint and test set',
            'note': 'inference-only intervention; models were trained without padding masking; differences include distribution shift, not proof retraining will improve quality'}
    (out / 'protocol.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Results: {out}', flush=True)
    summary, users = [], []
    rng = np.random.default_rng(42)
    for metrics_path in args.metrics:
        metrics_path = (ROOT / metrics_path).resolve()
        run = json.loads(metrics_path.read_text())
        checkpoint = (ROOT / run['checkpoint']).resolve()
        settings = model_arguments(checkpoint, run)
        if settings.no_filters or settings.item_size != item_count + 1:
            raise ValueError('Expected matching FMLP checkpoint, not SASRec')
        model = FMLPRecModel(settings)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        model.to(args.device)
        name = metrics_path.stem
        print(f'Comparing {name}...', flush=True)
        result = compare(model, args.device, sequences, samples, counts, item_groups, args.batch_size)
        for key, reference in [('sampled_hit_original', 'HIT@10'), ('sampled_ndcg_original', 'NDCG@10')]:
            if abs(result[key].mean() - run['test_metrics'][reference]) > .0002:
                raise RuntimeError(f'Original {key} mismatch with saved metrics')
        no_pad = lengths >= settings.max_seq_length
        if no_pad.any() and (result['relative_representation_change'][no_pad].max() > 1e-5 or
                             result['top10_overlap'][no_pad].min() < 1):
            raise RuntimeError('No-padding users should be unchanged')
        for label, mask in buckets:
            if not mask.any():
                continue
            row = {'model': run['model'], 'metrics_file': str(metrics_path), 'group': label, 'users': int(mask.sum()),
                   'mean_padding_fraction': float((1 - np.minimum(lengths[mask], settings.max_seq_length) / settings.max_seq_length).mean())}
            for key, values in result.items():
                row[key] = float(values[mask].mean())
            for key in ('full_ndcg', 'sampled_ndcg'):
                delta = (result[f'{key}_masked'] - result[f'{key}_original'])[mask]
                lo, hi = bootstrap_mean_interval(delta, rng)
                row[f'{key}_delta'] = float(delta.mean())
                row[f'{key}_delta_ci95_low'] = float(lo)
                row[f'{key}_delta_ci95_high'] = float(hi)
            summary.append(row)
        for i, user_id in enumerate(ids):
            users.append({'model': run['model'], 'metrics_file': str(metrics_path), 'user_id': user_id,
                          'history_length': int(lengths[i]), **{key: float(val[i]) for key, val in result.items()}})
        save_table(out / 'summary.csv', summary)
        save_table(out / 'per_user.csv', users)
        print(f"  NDCG@10 full: {result['full_ndcg_original'].mean():.4f} -> {result['full_ndcg_masked'].mean():.4f}", flush=True)
    print(f'Completed {len(args.metrics)} models: {out / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
