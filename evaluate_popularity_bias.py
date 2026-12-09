"""Evaluate saved Beauty models using full-catalog ranking and training popularity."""
import argparse
import ast
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from models import FMLPRecModel

ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = [
    'fmlp_metrics_full.json', 'sasrec_metrics_full.json',
    'fmlp_lowpass_metrics.json', 'fmlp_highpass_metrics.json', 'fmlp_bandstop_metrics.json',
    'fmlp_gaussian_cutoff03.json',
    'fmlp_butterworth_metrics.json', 'butterworth_order4_cutoff03.json',
    'fmlp_chebyshev1_metrics.json', 'chebyshev1_order2_cutoff03_ripple1.json',
    'chebyshev1_order4_cutoff03_ripple1.json', 'chebyshev1_order8_cutoff03_ripple1.json',
    'fmlp_chebyshev2_metrics.json', 'chebyshev2_order4_cutoff03_stop20.json',
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_sequences(path):
    ids, sequences = [], []
    for line in path.read_text().splitlines():
        parts = [int(x) for x in line.split()]
        if len(parts) < 4:
            raise ValueError(f'User {parts[0]} has too few interactions')
        ids.append(parts[0])
        sequences.append(parts[1:])
    if not sequences or len(set(ids)) != len(ids):
        raise ValueError('Empty data or duplicate user ids')
    return ids, sequences


def training_popularity(sequences, item_count, head_fraction):
    counts = np.zeros(item_count + 1, dtype=np.int64)
    for seq in sequences:
        np.add.at(counts, seq[:-2], 1)
    # Exact item fraction; smaller internal ID breaks popularity ties deterministically.
    n_head = math.ceil(item_count * head_fraction)
    ids = np.arange(1, item_count + 1)
    ordered = np.lexsort((ids, -counts[1:]))
    is_head = np.zeros(item_count + 1, dtype=bool)
    is_head[ids[ordered[:n_head]]] = True
    return counts, is_head


def model_arguments(checkpoint, metadata):
    log_path = checkpoint.with_suffix('.txt')
    first_line = log_path.read_text(encoding='utf-8').splitlines()[0]
    expression = ast.parse(first_line, mode='eval').body
    if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name) or expression.func.id != 'Namespace':
        raise ValueError(f'Could not parse settings from {log_path}')
    values = {arg.arg: ast.literal_eval(arg.value) for arg in expression.keywords}
    if values.get('soft_popularity_gate', False):
        # The checkpoint carries training-only popularity statistics as buffers.
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        values['item_log_popularity'] = saved['item_log_popularity']
        values['popularity_thresholds'] = saved['popularity_thresholds']
    values['filter_type'] = metadata.get('filter_type') or values.get('filter_type') or 'learnable'
    for name, metadata_name, fallback in [
        ('filter_order', 'filter_order', 4), ('filter_cutoff', 'filter_cutoff', 0.5),
        ('filter_ripple', 'filter_ripple_db', 1.0), ('filter_stop_attenuation', 'filter_stop_attenuation_db', 20.0)]:
        values[name] = metadata.get(metadata_name) or values.get(name) or fallback
    return SimpleNamespace(**values)


def save_table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(model, device, sequences, samples, counts, is_head, batch_size):
    n = len(sequences)
    hist_mean = np.asarray([counts[seq[:-1]].mean() for seq in sequences])
    hist_log_mean = np.asarray([np.log1p(counts[seq[:-1]]).mean() for seq in sequences])
    hist_tail_share = np.asarray([(~is_head[seq[:-1]]).mean() for seq in sequences])
    rec_mean_by_user = np.empty(n, dtype=np.float64)
    rec_log_mean_by_user = np.empty(n, dtype=np.float64)
    targets = np.asarray([seq[-1] for seq in sequences], dtype=np.int64)
    target_is_head = is_head[targets]
    hr = np.empty(n, dtype=np.float64)
    ndcg = np.empty(n, dtype=np.float64)
    sample_hits = np.empty(n, dtype=np.float64)
    sample_ndcg = np.empty(n, dtype=np.float64)
    exposure = np.zeros_like(counts)
    rec_pop_sum = 0.0
    rec_log_sum = 0.0
    tail_slots = 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            block = sequences[start:start + batch_size]
            b = len(block)
            max_len = model.args.max_seq_length
            data = np.zeros((b, max_len), dtype=np.int64)
            for i, seq in enumerate(block):
                hist = seq[:-1][-max_len:]
                data[i, -len(hist):] = hist
            inputs = torch.from_numpy(data).to(device)
            output = model(inputs)[:, -1, :]
            scores = output @ model.item_embeddings.weight.T
            # Compare the same 1+99 protocol as the authors' saved test results.
            candidates = torch.as_tensor(np.asarray([[seq[-1], *sample] for seq, sample in zip(block, samples[start:start+b])]), device=device)
            sampled_scores = scores.gather(1, candidates).cpu().numpy()
            sampled_rank = (-sampled_scores).argsort().argsort()[:, 0]
            sample_hits[start:start+b] = sampled_rank < 10
            sample_ndcg[start:start+b] = np.where(sampled_rank < 10, 1 / np.log2(sampled_rank + 2), 0)
            scores[:, 0] = -torch.inf
            # Exclude all observed history, not only the 50-token input window.
            row, col = [], []
            for i, seq in enumerate(block):
                row.extend([i] * len(seq[:-1]))
                col.extend(seq[:-1])
            scores[torch.as_tensor(row, device=device), torch.as_tensor(col, device=device)] = -torch.inf
            top = torch.topk(scores, k=10, dim=1).indices.cpu().numpy()
            hit_at = top == targets[start:start+b, None]
            hr[start:start+b] = hit_at.any(axis=1)
            ndcg[start:start+b] = (hit_at / np.log2(np.arange(2, 12))).sum(axis=1)
            np.add.at(exposure, top.ravel(), 1)
            tail_slots += np.count_nonzero(~is_head[top])
            rec_pop_sum += counts[top].sum()
            rec_log_sum += np.log1p(counts[top]).sum()
            rec_mean_by_user[start:start+b] = counts[top].mean(axis=1)
            rec_log_mean_by_user[start:start+b] = np.log1p(counts[top]).mean(axis=1)
        
    result = {
        'users': n, 'test_head_targets': int(target_is_head.sum()),
        'test_tail_targets': int((~target_is_head).sum()),
        'full_hit10': float(hr.mean()), 'full_ndcg10': float(ndcg.mean()),
        'head_hit10': float(hr[target_is_head].mean()), 'head_ndcg10': float(ndcg[target_is_head].mean()),
        'tail_hit10': float(hr[~target_is_head].mean()), 'tail_ndcg10': float(ndcg[~target_is_head].mean()),
        'tail_recommendation_share': float(tail_slots / (n * 10)),
        'mean_rec_train_popularity': float(rec_pop_sum / (n * 10)),
        'mean_history_train_popularity': float(hist_mean.mean()),
        'mean_history_tail_share': float(hist_tail_share.mean()),
        'mean_user_rec_minus_history_popularity': float((rec_mean_by_user - hist_mean).mean()),
        'users_rec_more_popular_than_history_share': float((rec_mean_by_user > hist_mean).mean()),
        'mean_rec_log1p_popularity': float(rec_log_sum / (n * 10)),
        'mean_history_log1p_popularity': float(hist_log_mean.mean()),
        'mean_user_rec_minus_history_log1p_popularity': float((rec_log_mean_by_user - hist_log_mean).mean()),
        'users_rec_more_log_popular_than_history_share': float((rec_log_mean_by_user > hist_log_mean).mean()),
        'coverage10': float(np.count_nonzero(exposure[1:]) / (len(counts) - 1)),
        'unique_recommended_items': int(np.count_nonzero(exposure[1:])),
        'sampled_hit10_check': float(sample_hits.mean()), 'sampled_ndcg10_check': float(sample_ndcg.mean()),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--head_fraction', type=float, default=0.2)
    parser.add_argument('--metrics', nargs='+', help='training metrics JSON files; default: available full runs')
    parser.add_argument('--output_root', type=Path, default=ROOT / 'experiments')
    args = parser.parse_args()
    if not 0 < args.head_fraction < 1 or args.batch_size < 1:
        parser.error('head fraction must be in (0,1); batch size must be positive')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    paths = [Path(p).resolve() for p in args.metrics] if args.metrics else [ROOT / 'output' / p for p in DEFAULT_RESULTS if (ROOT / 'output' / p).is_file()]
    if not paths:
        parser.error('No completed training result files found')
    data_file = ROOT / 'data' / 'Beauty.txt'
    sample_file = ROOT / 'data' / 'Beauty_sample.txt'
    ids, sequences = load_sequences(data_file)
    sample_ids, samples = load_sequences(sample_file)
    if ids != sample_ids or any(len(row) != 99 for row in samples):
        raise ValueError('Sample users or sample sizes do not match sequences')
    if any(seq[-1] in seq[:-1] for seq in sequences):
        raise ValueError('Some targets occur in history; define a repeat-aware protocol first')
    item_count = max(max(seq) for seq in sequences)
    observed_items = set(item for seq in sequences for item in seq)
    if observed_items != set(range(1, item_count + 1)):
        raise ValueError('Item IDs must be contiguous from 1')
    counts, is_head = training_popularity(sequences, item_count, args.head_fraction)
    target_groups = is_head[np.asarray([seq[-1] for seq in sequences])]
    if target_groups.all() or not target_groups.any():
        raise ValueError('Both target groups must be nonempty')
    out = args.output_root.resolve() / ('popularity-bias-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True)
    metadata = {'data_sha256': {p.name: sha256(p) for p in (data_file, sample_file)},
                'protocol': {'popularity': 'interaction count from each complete history excluding last two',
                             'history': 'all previous interactions including validation, not just 50 model tokens',
                             'ranking': 'all items except ID 0 and all user history; no test targets in history',
                             'head': 'ceil(fraction * catalog size), descending train counts, ascending item ID for ties',
                             'coverage_denominator': 'all real item IDs in processed catalog',
                             'k': 10, 'head_fraction': args.head_fraction},
                'users': len(sequences), 'items': item_count, 'head_items': int(is_head.sum()),
                'tail_items': int(item_count-is_head.sum()),
                'min_head_train_count': int(counts[is_head].min()),
                'max_tail_train_count': int(counts[1:][~is_head[1:]].max()),
                'items_zero_train_interactions': int((counts[1:] == 0).sum()),
                'zero_train_interaction_test_targets': int((counts[np.asarray([seq[-1] for seq in sequences])] == 0).sum()),
                'head_train_interaction_share': float(counts[is_head].sum() / counts.sum()),
                'boundary_tie_count_in_head': int(((counts == counts[is_head].min()) & is_head).sum()),
                'boundary_tie_count_in_tail': int(((counts[1:] == counts[is_head].min()) & ~is_head[1:]).sum()),
                'test_head_targets': int(target_groups.sum()), 'test_tail_targets': int((~target_groups).sum()),
                'torch_version': torch.__version__, 'device': args.device}
    (out / 'protocol.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Results: {out}', flush=True)
    print(f"Head: {metadata['head_items']} items; tail: {metadata['tail_items']} items. Test targets: {metadata['test_head_targets']} head, {metadata['test_tail_targets']} tail.", flush=True)
    rows = []
    for metric_path in paths:
        run = json.loads(metric_path.read_text())
        checkpoint = (ROOT / run['checkpoint']).resolve()
        settings = model_arguments(checkpoint, run)
        if settings.item_size != item_count + 1:
            raise ValueError(f'Item size mismatch: {checkpoint}')
        label = f"{run['model']} | {metric_path.stem}"
        print(f'Evaluating {label} ...', flush=True)
        model = FMLPRecModel(settings)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        model.to(args.device)
        scores = evaluate(model, args.device, sequences, samples, counts, is_head, args.batch_size)
        stored = run['test_metrics']
        if abs(scores['sampled_hit10_check'] - stored['HIT@10']) > 0.0002 or abs(scores['sampled_ndcg10_check'] - stored['NDCG@10']) > 0.0002:
            raise RuntimeError(f'Sampled quality does not match stored metrics for {label}: {scores}')
        row = {'model': run['model'], 'metrics_file': str(metric_path), 'checkpoint': str(checkpoint),
               'filter_type': run.get('filter_type') or ('none' if run['model'] == 'SASRec' else 'learnable'),
               'filter_order': run.get('filter_order'), 'filter_cutoff': run.get('filter_cutoff'),
               'seed': run['seed'], **scores}
        rows.append(row)
        save_table(out / 'summary.csv', rows)
        (out / 'summary.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        print(f"  full HIT@10={scores['full_hit10']:.4f}, tail share={scores['tail_recommendation_share']:.4f}, coverage={scores['coverage10']:.4f}", flush=True)
        del model
    print(f'Completed {len(rows)} models; summary: {out / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
