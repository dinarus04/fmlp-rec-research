"""Evaluate a sequential checkpoint on fixed candidates and the full test catalog."""
import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np
import torch

from main import build_parser
from models import FMLPRecModel, prefix_alpha
from sasrec_original import OriginalSASRec
from trainers import Trainer
from utils import get_dataloder, get_metric, get_seq_dic, set_seed


def saved_arguments(path):
    with path.open() as stream:
        call = ast.parse(stream.readline().strip(), mode="eval").body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "Namespace":
        raise ValueError(f"Unrecognized training configuration in {path}")
    return {arg.arg: ast.literal_eval(arg.value) for arg in call.keywords}


def rank_metrics(ranks):
    result = {}
    for cutoff in (1, 5, 10):
        hit, ndcg, mrr = get_metric(ranks - 1, cutoff)
        result[f"HR@{cutoff}"] = hit
        result[f"NDCG@{cutoff}"] = ndcg
    result["MRR"] = mrr
    return result


@torch.inference_mode()
def evaluate(trainer, loader, users, histories, folder, split):
    ranks = []
    catalog_ranks = []
    drift = trainer.args.model_name == "drift_adaptive"
    catalog = split == "test"
    fields = ["user_id", "target_item_id", "sampled_rank"]
    if drift:
        fields.append("alpha")
    if catalog:
        fields += ["catalog_rank", *[f"top_{i}" for i in range(1, 11)]]
    with (folder / f"{split}_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for indices, ids, targets, _, negatives, *features in loader:
            ids = ids.to(trainer.device)
            candidates = torch.cat((targets[:, None], negatives), dim=1).to(trainer.device)
            states = trainer.model(ids, *[x.to(trainer.device) for x in features])[:, -1]
            scores = trainer.predict_sample(states, candidates).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite {split} scores")
            sampled = (-scores).argsort().argsort()[:, 0] + 1
            ranks.extend(sampled)
            alphas = prefix_alpha(ids, trainer.model.item_embeddings(ids)).flatten().tolist() if drift else []
            if catalog:
                full = trainer.predict_full(states).cpu().numpy()
                if not np.isfinite(full).all():
                    raise ValueError("Nonfinite catalog scores")
            for j, (index, target) in enumerate(zip(indices.tolist(), targets.tolist())):
                row = [users[index], target, sampled[j]]
                if drift:
                    row.append(alphas[j])
                if catalog:
                    scores_row = full[j]
                    target_score = scores_row[target]
                    scores_row[histories[index][:-1]] = -np.inf
                    scores_row[0] = -np.inf
                    scores_row[target] = target_score
                    # Stable ties in catalog order (ascending item ID).
                    order = np.argsort(-scores_row, kind="stable")
                    rank = np.flatnonzero(order == target).item() + 1
                    catalog_ranks.append(rank)
                    row.extend([rank, *order[:10].tolist()])
                writer.writerow(row)
    if len(ranks) != len(users):
        raise ValueError(f"Incomplete {split} predictions")
    metrics = {"sampled": rank_metrics(np.asarray(ranks))}
    if catalog:
        metrics["catalog"] = rank_metrics(np.asarray(catalog_ranks))
    return metrics


def export(summary_path, folder, device=None, data_dir=None):
    summary = json.loads(summary_path.read_text())
    checkpoint = summary_path.parent / (summary["checkpoint"] + ".pt")
    config = saved_arguments(checkpoint.with_suffix(".txt"))
    args = build_parser().parse_args([])
    vars(args).update(config)
    if args.data_name not in ("Toys_and_Games", "Beauty"):
        raise ValueError("This evaluation requires Toys_and_Games or Beauty histories")
    if args.time_mode not in ("none", "gap", "gap_concat", "grid"):
        raise ValueError(f"Unsupported checkpoint time mode: {args.time_mode}")
    if device:
        args.device = device
    if data_dir:
        args.data_dir = str(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    seq, max_item = get_seq_dic(args)
    args.item_size = max_item + 1
    _, valid, test = get_dataloder(args, seq)
    model = OriginalSASRec(args) if args.model_name == "sasrec_original" else FMLPRecModel(args)
    trainer = Trainer(model, None, valid, test, args)
    trainer.load(checkpoint)
    trainer.model.eval()
    with open(args.data_file) as stream:
        users = [int(line.split(maxsplit=1)[0]) for line in stream]
    with open(args.sample_file) as stream:
        for uid, line in zip(users, stream, strict=True):
            if uid != int(line.split(maxsplit=1)[0]):
                raise ValueError("Misaligned candidate file")
    metrics = {split: evaluate(trainer, loader, users, seq["user_seq"], folder, split)
               for split, loader in (("valid", valid), ("test", test))}
    selected_by_mrr = not args.full_sort or args.model_name in ("sasrec_original", "causal_fft")
    if selected_by_mrr and args.device == config["device"]:
        if not np.isclose(metrics["valid"]["sampled"]["MRR"], summary["best_validation_score"], atol=1e-6, rtol=0):
            raise ValueError("Reloaded validation MRR differs from the training run")
    if args.model_name == "drift_adaptive":
        with (folder / "filters.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["block", "frequency", "q", "mean_abs_W"])
            for index, layer in enumerate(model.item_encoder.layer, 1):
                filt = layer.filterlayer
                amplitudes = torch.view_as_complex(filt.complex_weight.cpu()).abs().mean(dim=-1).flatten()
                for freq, (q, amp) in enumerate(zip(filt.q.tolist(), amplitudes.tolist())):
                    writer.writerow([index, freq, q, amp])
    stem = checkpoint.stem
    with checkpoint.with_name(stem + "-timing.csv").open() as stream:
        timing = list(csv.DictReader(stream))
    train = [float(row["seconds"]) for row in timing if row["phase"] == "train"]
    metrics.update(summary, n_users=len(users), n_items=max_item,
                   parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   mean_train_epoch_seconds=float(np.mean(train)), total_train_seconds=sum(train),
                   train_valid_seconds=sum(float(r["seconds"]) for r in timing if r["phase"] in ("valid", "train")),
                   evaluation_device=args.device)
    memory_file = checkpoint.with_name(stem + "-memory.json")
    if memory_file.exists():
        metrics["memory"] = json.loads(memory_file.read_text())
    temp = folder / "metrics.tmp"
    temp.write_text(json.dumps(metrics, indent=2, allow_nan=False))
    temp.replace(folder / "metrics.json")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory with one *-validation.json, or that JSON file")
    parser.add_argument("--out", type=Path, help="destination (default: checkpoint directory)")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="default: training device")
    parser.add_argument("--data-dir", type=Path, help="override the data directory saved during training")
    args = parser.parse_args()
    summary = args.run
    if summary.is_dir():
        matches = list(summary.glob("*-validation.json"))
        if len(matches) != 1:
            parser.error("Pass a specific *-validation.json, or a directory with exactly one such file")
        summary = matches[0]
    scores = export(summary, args.out or summary.parent, args.device, args.data_dir)
    print(json.dumps(scores["test"], indent=2))
