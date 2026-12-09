"""Extended offline popularity diagnostics for saved Beauty checkpoints."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from evaluate_popularity_bias import (ROOT, DEFAULT_RESULTS, load_sequences,
                                      training_popularity, model_arguments,
                                      save_table, sha256)
from models import FMLPRecModel


def item_buckets(counts):
    n = len(counts) - 1
    k = math.ceil(.2 * n)
    ids = np.arange(1, n + 1)
    order = ids[np.lexsort((ids, -counts[1:]))]
    groups = np.full(n + 1, -1, dtype=np.int8)
    groups[order[:k]] = 0  # head20
    groups[order[k:n-k]] = 1  # mid60
    groups[order[n-k:]] = 2  # tail20
    return groups


def user_buckets(ids, sequences, counts):
    # Training history only: neither validation nor test interaction is used.
    profile = np.array([np.log1p(counts[seq[:-2]]).mean() for seq in sequences])
    order = np.lexsort((np.asarray(ids), profile))
    k = math.ceil(.2 * len(ids))
    groups = np.full(len(ids), 1, dtype=np.int8)
    groups[order[:k]] = 0  # niche
    groups[order[-k:]] = 2  # mainstream
    return groups


def js_divergence(p, q):
    """Jensen-Shannon divergence in bits; zero entries contribute zero."""
    mid = (p + q) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        left = np.where(p > 0, p * np.log2(p / mid), 0).sum(axis=1)
        right = np.where(q > 0, q * np.log2(q / mid), 0).sum(axis=1)
    return (left + right) / 2


def gini(counts):
    values = np.sort(np.asarray(counts, dtype=np.float64))
    if not values.sum():
        return 0.0
    return float((2 * np.dot(np.arange(1, len(values) + 1), values) /
                  (len(values) * values.sum())) - (len(values) + 1) / len(values))


def recommend(model, device, sequences, batch_size):
    ranked = np.empty((len(sequences), 10), dtype=np.int32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            block = sequences[start:start + batch_size]
            inputs = np.zeros((len(block), model.args.max_seq_length), dtype=np.int64)
            rows, cols = [], []
            for i, seq in enumerate(block):
                hist = seq[:-1][-model.args.max_seq_length:]
                inputs[i, -len(hist):] = hist
                rows.extend([i] * len(seq[:-1]))
                cols.extend(seq[:-1])
            output = model(torch.from_numpy(inputs).to(device))[:, -1, :]
            scores = output @ model.item_embeddings.weight.T
            scores[:, 0] = -torch.inf
            scores[torch.as_tensor(rows, device=device), torch.as_tensor(cols, device=device)] = -torch.inf
            ranked[start:start + len(block)] = torch.topk(scores, 10, dim=1).indices.cpu().numpy()
    return ranked


def calculate(ranked, sequences, counts, item_group, user_group):
    n = len(sequences)
    target = np.array([seq[-1] for seq in sequences])
    hit = ranked == target[:, None]
    hr = hit.any(axis=1).astype(float)
    ndcg = (hit / np.log2(np.arange(2, 12))).sum(axis=1)
    rec_group = item_group[ranked]
    rec_dist = np.stack([(rec_group == b).mean(axis=1) for b in range(3)], axis=1)
    hist_dist = np.array([np.bincount(item_group[seq[:-1]], minlength=3) / len(seq[:-1]) for seq in sequences])
    divergence = js_divergence(hist_dist, rec_dist)
    hist_pop = np.array([counts[seq[:-1]].mean() for seq in sequences])
    rec_pop = counts[ranked].mean(axis=1)
    exposures = np.bincount(ranked.ravel(), minlength=len(counts))[1:]
    total = exposures.sum()
    p = exposures[exposures > 0] / total
    entropy = float(-(p * np.log2(p)).sum())
    corr = float(spearmanr(counts[1:], exposures).statistic)
    catalog_group = item_group[1:]
    summary = {
        'hit10': float(hr.mean()), 'ndcg10': float(ndcg.mean()),
        'arp': float(rec_pop.mean()), 'history_mean_popularity': float(hist_pop.mean()),
        'popularity_lift': float((rec_pop.mean() - hist_pop.mean()) / hist_pop.mean()),
        'aplt_tail20': float((rec_group == 2).mean()),
        'tail20_avg_items_per_user': float((rec_group == 2).sum() / n),
        'tail20_catalog_coverage': float(((exposures > 0) & (catalog_group == 2)).sum() / (catalog_group == 2).sum()),
        'aplt_tail80': float((rec_group != 0).mean()),
        'coverage10': float((exposures > 0).mean()),
        'gini_item_frequency': gini(exposures),
        'entropy_bits': entropy, 'entropy_normalized': float(entropy / np.log2(len(exposures))),
        'spearman_train_pop_vs_top10_frequency': corr,
        'mean_jsd_bits_20_60_20': float(divergence.mean()),
    }
    item_rows = []
    for group, name in enumerate(('head20', 'mid60', 'tail20')):
        mask = item_group[target] == group
        item_rows.append({'item_group': name, 'test_targets': int(mask.sum()),
                          'hit10': float(hr[mask].mean()), 'ndcg10': float(ndcg[mask].mean())})
    user_rows = []
    for group, name in enumerate(('niche20', 'middle60', 'mainstream20')):
        mask = user_group == group
        h, a = float(hist_pop[mask].mean()), float(rec_pop[mask].mean())
        user_rows.append({'user_group': name, 'users': int(mask.sum()), 'hit10': float(hr[mask].mean()),
                          'ndcg10': float(ndcg[mask].mean()), 'arp': a, 'history_mean_popularity': h,
                          'popularity_lift': (a - h) / h if h else None,
                          'history_tail20_share': float(hist_dist[mask, 2].mean()),
                          'rec_tail20_share': float(rec_dist[mask, 2].mean()),
                          'mean_jsd_bits_20_60_20': float(divergence[mask].mean())})
    return summary, item_rows, user_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--metrics', nargs='+', help='training metrics JSON files; default: all available completed runs')
    parser.add_argument('--output_root', type=Path, default=ROOT / 'experiments')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    metrics_paths = [Path(p).resolve() for p in args.metrics] if args.metrics else [ROOT / 'output' / p for p in DEFAULT_RESULTS if (ROOT / 'output' / p).is_file()]
    if not metrics_paths:
        parser.error('No completed training result files found')
    data_file = ROOT / 'data' / 'Beauty.txt'
    ids, sequences = load_sequences(data_file)
    if any(seq[-1] in seq[:-1] for seq in sequences):
        raise ValueError('Some test targets occur in history; a repeat-aware protocol is required')
    n_items = max(max(s) for s in sequences)
    if set(x for seq in sequences for x in seq) != set(range(1, n_items + 1)):
        raise ValueError('Expected contiguous IDs 1..n')
    counts, _ = training_popularity(sequences, n_items, .2)
    ig = item_buckets(counts)
    ug = user_buckets(ids, sequences, counts)
    if not all((ug == b).any() for b in range(3)):
        raise ValueError('Empty user bucket')
    out = args.output_root.resolve() / ('popularity-extended-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True)
    metadata = {'data_sha256': sha256(data_file), 'users': len(ids), 'items': n_items,
                'item_buckets': {name: int((ig == i).sum()) for i, name in enumerate(('head20', 'mid60', 'tail20'))},
                'item_target_counts': {name: int(sum(ig[s[-1]] == i for s in sequences)) for i, name in enumerate(('head20', 'mid60', 'tail20'))},
                'user_buckets': {name: int((ug == i).sum()) for i, name in enumerate(('niche20', 'middle60', 'mainstream20'))},
                'item_bucket_definition': 'descending training interaction count; top and bottom ceil(20%) items, middle remainder; ascending item ID breaks ties',
                'user_bucket_definition': 'ascending mean log1p item popularity in training history; bottom/top ceil(20%); ascending user ID breaks ties',
                'popularity': 'interaction count from all per-user training prefixes, last two excluded',
                'history': 'all previous interactions including validation when forming test recommendations',
                'candidates': 'full catalog excluding ID 0 and all previously interacted items; no test targets in history',
                'aclt_note': 'tail20_avg_items_per_user is the mean tail-item count per list (K * APLT); tail20_catalog_coverage is fraction of distinct tail items recommended at least once',
                'gini_entropy_spearman': 'item frequencies in top-10 lists; includes zero-frequency items; hypothetical offline recommendations, not logged impressions',
                'calibration': 'Jensen-Shannon divergence in bits between three-bucket history and recommendation distributions; 0 log 0 = 0, no smoothing',
                'ips': 'not computed: display/exposure propensity is unavailable',
                'torch_version': torch.__version__, 'device': args.device}
    (out / 'protocol.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Results: {out}', flush=True)
    summaries, item_rows, user_rows = [], [], []
    for path in metrics_paths:
        run = json.loads(path.read_text())
        ckpt = (ROOT / run['checkpoint']).resolve()
        settings = model_arguments(ckpt, run)
        if settings.item_size != n_items + 1:
            raise ValueError(f'Item size mismatch: {ckpt}')
        print(f"Evaluating {run['model']} ({path.name})", flush=True)
        model = FMLPRecModel(settings)
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
        model.to(args.device)
        ranked = recommend(model, args.device, sequences, args.batch_size)
        summary, items, users = calculate(ranked, sequences, counts, ig, ug)
        base = {'model': run['model'], 'filter_type': run.get('filter_type') or ('none' if run['model'] == 'SASRec' else 'learnable'),
                'filter_order': run.get('filter_order'), 'filter_cutoff': run.get('filter_cutoff'),
                'seed': run['seed'], 'metrics_file': str(path), 'checkpoint': str(ckpt)}
        summaries.append({**base, **summary})
        item_rows.extend([{**base, **item} for item in items])
        user_rows.extend([{**base, **user} for user in users])
        for name, rows in (('summary.csv', summaries), ('item_groups.csv', item_rows), ('user_groups.csv', user_rows)):
            save_table(out / name, rows)
        (out / 'summary.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
        print(f"  NDCG@10={summary['ndcg10']:.4f}; Gini={summary['gini_item_frequency']:.4f}; JSD={summary['mean_jsd_bits_20_60_20']:.4f}", flush=True)
        del model
    print(f'Completed {len(summaries)} models. Results: {out}', flush=True)


if __name__ == '__main__':
    main()
