"""Analyze padding spectra and first-filter leakage using saved Beauty models."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from evaluate_popularity_bias import ROOT, load_sequences, model_arguments, save_table, sha256
from models import FMLPRecModel

DEFAULT_MODELS = ['output/fmlp_metrics_full.json', 'output/chebyshev1_order4_cutoff03_ripple1.json']


def spectral_energy(x):
    """One-sided orthonormal rFFT energy with Parseval endpoint weights."""
    spectrum = torch.fft.rfft(x, dim=1, norm='ortho')
    power = spectrum.abs().square().sum(dim=-1)
    factor = torch.full((power.size(1),), 2., device=x.device)
    factor[0] = 1.
    if x.size(1) % 2 == 0:
        factor[-1] = 1.
    return spectrum, power * factor


def normalize(power):
    total = power.sum(dim=1, keepdim=True)
    return torch.where(total > 0, power / total.clamp_min(1e-30), torch.nan)


def analyze(model, histories, batch_size):
    length = model.args.max_seq_length
    layer = model.item_encoder.layer[0].filterlayer
    if layer.filter_type == 'learnable':
        weight = torch.view_as_complex(layer.complex_weight)
    elif layer.filter_type in ('butterworth', 'chebyshev1', 'chebyshev2', 'gaussian'):
        weight = layer.frequency_response
    else:
        raise ValueError('This analysis currently supports learnable or smooth fixed filters')
    all_fields = []
    spec_store = {'full': [], 'real': [], 'padding': []}
    with torch.inference_mode():
        for start in range(0, len(histories), batch_size):
            chunk = histories[start:start + batch_size]
            tokens = np.zeros((len(chunk), length), dtype=np.int64)
            for i, history in enumerate(chunk):
                short = history[-length:]
                tokens[i, -len(short):] = short
            data = torch.from_numpy(tokens)
            real = (data != 0).unsqueeze(-1)
            x = model.add_position_embedding(data)
            x_real = x * real
            x_pad = x * (~real)
            X, full_energy = spectral_energy(x)
            _, real_energy = spectral_energy(x_real)
            Xpad, pad_energy = spectral_energy(x_pad)
            # Frequency contribution of padding, evaluated at real positions.
            y_full = torch.fft.irfft(X * weight, n=length, dim=1, norm='ortho') * real
            y_pad = torch.fft.irfft(Xpad * weight, n=length, dim=1, norm='ortho') * real
            full_norm = y_full.square().sum(dim=(1, 2)).sqrt()
            pad_norm = y_pad.square().sum(dim=(1, 2)).sqrt()
            ratio = torch.where(full_norm > 1e-12, pad_norm / full_norm, torch.nan)
            pad_share = pad_energy.sum(1) / full_energy.sum(1).clamp_min(1e-30)
            full_norm_spectrum = normalize(full_energy)
            fields = torch.stack((real.squeeze(-1).sum(1), pad_share, ratio,
                                  full_norm_spectrum[:, :9].sum(1),
                                  full_norm_spectrum[:, 9:17].sum(1),
                                  full_norm_spectrum[:, 17:].sum(1)), dim=1)
            all_fields.append(fields.cpu().numpy())
            for key, energy in [('full', full_energy), ('real', real_energy), ('padding', pad_energy)]:
                spec_store[key].append(normalize(energy).cpu().numpy())
    return np.concatenate(all_fields), {key: np.concatenate(parts) for key, parts in spec_store.items()}


def summarize_rows(rows, masks, model_name, cohort):
    records = []
    for group, mask in masks:
        if not mask.any():
            continue
        v = rows[mask]
        valid = v[np.isfinite(v[:, 2]), 2]
        records.append({'model': model_name, 'cohort': cohort, 'group': group, 'users': len(v),
                        'mean_actual_length': float(v[:, 0].mean()),
                        'mean_padding_fraction': float((1 - v[:, 0] / 50).mean()),
                        'mean_padding_input_energy_share': float(v[:, 1].mean()),
                        'leakage_ratio_mean': float(valid.mean()) if len(valid) else None,
                        'leakage_ratio_median': float(np.median(valid)) if len(valid) else None,
                        'leakage_ratio_p25': float(np.quantile(valid, .25)) if len(valid) else None,
                        'leakage_ratio_p75': float(np.quantile(valid, .75)) if len(valid) else None,
                        'full_low_energy_fraction_mean': float(v[:, 3].mean()),
                        'full_mid_energy_fraction_mean': float(v[:, 4].mean()),
                        'full_high_energy_fraction_mean': float(v[:, 5].mean())})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', nargs='+', default=DEFAULT_MODELS)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--output_root', type=Path, default=ROOT / 'experiments')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    torch.set_num_threads(4)
    data_file = ROOT / 'data' / 'Beauty.txt'
    ids, sequences = load_sequences(data_file)
    histories = [seq[:-1] for seq in sequences]
    lengths = np.array([min(len(h), 50) for h in histories])
    matched_indices = [i for i, h in enumerate(histories) if len(h) >= 50]
    out = args.output_root.resolve() / ('padding-spectrum-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True)
    meta = {'data_sha256': sha256(data_file), 'device': 'cpu', 'models': args.metrics,
            'sequence_length': 50, 'context': 'history before held-out test item; last 50 interactions',
            'matched_cohort': 'same users with at least 50 history items; last 5, 10, 20 or 50',
            'matched_users': len(matched_indices), 'fft': 'orthonormal rfft on sequence positions',
            'rfft_energy': 'one-sided power summed across embedding dimensions; DC and Nyquist weight 1, others weight 2',
            'bins': {'low': '0-8', 'mid': '9-16', 'high': '17-25'},
            'padding_input_energy_share': 'squared norm of pad-position vectors / squared norm of all vectors before FFT',
            'leakage_ratio': 'L2 norm at real positions of IFFT(W*FFT(padding-only input)) divided by L2 norm at real positions of IFFT(W*FFT(full input)); before residual and LayerNorm; may exceed 1 due to cancellation',
            'spectrum_normalization': 'energy fractions normalized within each user and component, then averaged; no-padding component excluded when empty',
            'warning': 'truncating histories changes observed items as well as padding; this is not a causal isolation of padding'}
    (out / 'protocol.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    summaries, spectra, individuals = [], [], []
    print(f'Results: {out}', flush=True)
    for name in args.metrics:
        metrics_path = (ROOT / name).resolve()
        run = json.loads(metrics_path.read_text())
        checkpoint = (ROOT / run['checkpoint']).resolve()
        settings = model_arguments(checkpoint, run)
        if settings.no_filters or settings.max_seq_length != 50:
            raise ValueError('Expected an FMLP checkpoint with sequence length 50')
        model = FMLPRecModel(settings)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        model.eval()
        model_name = metrics_path.stem
        print(f'Analyzing {model_name}...', flush=True)
        rows, spec = analyze(model, histories, args.batch_size)
        categories = [('4-5', lengths <= 5), ('6-10', (lengths >= 6) & (lengths <= 10)),
                      ('11-20', (lengths >= 11) & (lengths <= 20)), ('21+', lengths >= 21),
                      ('all', np.ones(len(ids), dtype=bool))]
        summaries += summarize_rows(rows, categories, model_name, 'natural')
        for group, mask in categories:
            for component, values in spec.items():
                valid = values[mask]
                valid = valid[np.isfinite(valid).all(axis=1)]
                if len(valid):
                    mean = valid.mean(axis=0)
                    spectra.extend({'model': model_name, 'cohort': 'natural', 'group': group,
                                    'component': component, 'users': len(valid), 'bin': i,
                                    'frequency_normalized': i / 25, 'mean_energy_fraction': float(v)}
                                   for i, v in enumerate(mean))
        for i, v in enumerate(rows):
            individuals.append({'model': model_name, 'user_id': ids[i], 'history_length': len(histories[i]),
                                'used_length': int(v[0]), 'padding_input_energy_share': float(v[1]),
                                'leakage_ratio': float(v[2]) if np.isfinite(v[2]) else None})
        for window in (5, 10, 20, 50):
            matched = [histories[i][-window:] for i in matched_indices]
            mrows, mspec = analyze(model, matched, args.batch_size)
            summaries += summarize_rows(mrows, [(str(window), np.ones(len(mrows), dtype=bool))], model_name, 'matched_suffix')
            for component, values in mspec.items():
                valid = values[np.isfinite(values).all(axis=1)]
                if len(valid):
                    spectra.extend({'model': model_name, 'cohort': 'matched_suffix', 'group': str(window),
                                    'component': component, 'users': len(valid), 'bin': i,
                                    'frequency_normalized': i / 25, 'mean_energy_fraction': float(v)}
                                   for i, v in enumerate(valid.mean(axis=0)))
        save_table(out / 'summary.csv', summaries)
        save_table(out / 'spectra.csv', spectra)
        save_table(out / 'per_user.csv', individuals)
    print(f'Completed {len(args.metrics)} models; summary: {out / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
