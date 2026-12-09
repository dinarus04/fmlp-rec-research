"""Benchmark the four Toys models on Apple MPS using seed-42 checkpoints."""
import argparse
import ast
import csv
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from main import build_parser
from models import FMLPRecModel
from modules import CausalFilterLayer, FilterLayer, SelfAttention
from mps_memory import sample_mps_memory
from sasrec_original import OriginalSASRec, SASRecBlock, SASRecTrainingDataset

OUTPUT = ROOT / "output"
RUN_DIRS = {
    "FMLP-Rec": "fmlp",
    "Original SASRec": "sasrec",
    "FMLP-Rec --no_filters": "no_filters",
    "Causal FFT-FMLP": "causal_fft",
}
LENGTHS = (50, 100, 200, 500)
REPEATS = 7


def save_rows(name, rows, folder):
    with (folder / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def config(model, length=50):
    args = build_parser().parse_args([])
    if model == "Causal FFT-FMLP":
        args.model_name = "causal_fft"
    args.item_size = 11925
    args.no_filters = model == "FMLP-Rec --no_filters"
    args.max_seq_length = length
    return args


def histories():
    with (ROOT / "data/Toys_and_Games.txt").open() as stream:
        return [list(map(int, row.split())) for row in stream]


def train_targets(runs, out):
    seqs = [row[1:] for row in histories()]
    args = config("Original SASRec")
    dataset = SASRecTrainingDataset(args, seqs)
    lengths = torch.tensor([len(seq)-1 for seq, _ in dataset.samples])
    prefix_count = sum(min(len(seq)-2, args.max_seq_length) for seq in seqs)
    results = []
    for model, folder in runs.items():
        timing, = folder.glob("*-timing.csv")
        with timing.open() as stream:
            epochs = [r for r in csv.DictReader(stream) if r["phase"] == "train"]
        if model == "Original SASRec":
            # Replay only CPU initialization and DataLoader sampling. Dropout in the
            # original run was on MPS; training negatives use Python's separate RNG.
            torch.manual_seed(42)
            OriginalSASRec(args)
            sampler = torch.utils.data.RandomSampler(lengths, replacement=True)
            train = torch.utils.data.DataLoader(lengths, sampler=sampler, batch_size=args.batch_size)
            valid = torch.utils.data.DataLoader(range(len(seqs)), batch_size=args.batch_size)
        if model == "Causal FFT-FMLP":
            checkpoint, = folder.glob("*.pt")
            counts = {}
            for line in checkpoint.with_suffix(".txt").read_text().splitlines():
                if line.startswith("{"):
                    record = ast.literal_eval(line)
                    if "positive_targets" in record:
                        counts[record["epoch"]] = record["positive_targets"]
        for row in epochs:
            if model == "Original SASRec":
                assert int(row["samples"]) == len(lengths)
                targets = sum(batch.sum().item() for batch in train)
                iter(valid)  # advance the CPU DataLoader base seed as in validation
            elif model == "Causal FFT-FMLP":
                targets = counts[int(row["epoch_index"])]
            else:
                targets = int(row["samples"])
                assert targets == prefix_count
            results.append(dict(model=model, epoch=int(row["epoch_index"])+1, targets=targets,
                                seconds=float(row["seconds"]), expected_targets=(
                                    lengths.sum().item() if model in ("Original SASRec", "Causal FFT-FMLP") else targets)))
    save_rows("training_targets.csv", results, out)


def test_batches():
    seqs = histories()
    with (ROOT / "data/Toys_and_Games_sample.txt").open() as stream:
        negatives = [list(map(int, row.split())) for row in stream]
    batches = []
    assert len(seqs) == len(negatives) == 19412
    for start in range(0, len(seqs), 256):
        inputs, candidates, seen_rows, seen_items = [], [], [], []
        for j,(row, neg) in enumerate(zip(seqs[start:start+256], negatives[start:start+256], strict=True)):
            user, *history, target = row
            assert neg[0] == user and len(neg) == 100
            tail = history[-50:]
            inputs.append([0]*(50-len(tail)) + tail)
            candidates.append([target, *neg[1:]])
            seen = (set(history) | {0}) - {target}
            seen_rows.extend([j]*len(seen))
            seen_items.extend(seen)
        batches.append(tuple(torch.tensor(a, device="mps") for a in (inputs,candidates,seen_rows,seen_items)))
    return batches


@torch.inference_mode()
def inference(runs, output_dir):
    batches = test_batches()
    models = {}
    paths = {}
    quality = {}
    for name, folder in runs.items():
        args = config(name)
        ckpt, = folder.glob("*.pt")
        net = OriginalSASRec(args) if name == "Original SASRec" else FMLPRecModel(args)
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        models[name] = net.to("mps").eval()
        paths[name] = ckpt.name

    def predict(net, batch, task):
        ids, candidates, seen_rows, seen_items = batch
        last = net(ids)[:, -1]
        if task == "encoder":
            return last
        if task == "sample100":
            return torch.bmm(net.item_embeddings(candidates), last.unsqueeze(-1)).squeeze(-1)
        scores = last @ net.item_embeddings.weight.T
        scores[seen_rows, seen_items] = -torch.inf
        return scores.topk(10).indices

    tasks = [(name,task) for name in models for task in ("encoder","sample100","catalog_top10")]
    for name,task in tasks:
        for batch in (batches[0], batches[-1]):
            value = predict(models[name],batch,task)
            assert value.isfinite().all().item()
            if task == "catalog_top10":
                assert (value > 0).all().item()
    # Confirm that evaluation uses the published test split and checkpoint.
    for name, net in models.items():
        scores = np.concatenate([predict(net,b,"sample100").cpu().numpy() for b in batches])
        ranks = (-scores).argsort().argsort()[:,0] + 1
        mrr = float(np.mean(1/ranks))
        metrics_file = runs[name] / "metrics.json"
        if metrics_file.exists():
            expected = json.loads(metrics_file.read_text())["test"]["sampled"]["MRR"]
            if abs(mrr - expected) > 0.000051:
                raise ValueError(f"{name}: checkpoint MRR {mrr} differs from exported MRR {expected}")
        quality[name] = mrr
    rows = []
    rng = random.Random(42)
    for repeat in range(REPEATS):
        rng.shuffle(tasks)
        for name,task in tasks:
            torch.mps.synchronize()
            start = perf_counter()
            for batch in batches:
                predict(models[name],batch,task)
            torch.mps.synchronize()
            rows.append(dict(model=name, task=task, repeat=repeat+1, seconds=perf_counter()-start,
                             histories=19412, batches=len(batches)))
    save_rows("inference.csv",rows,output_dir)
    (output_dir/"environment.json").write_text(json.dumps(dict(torch=torch.__version__, system=platform.platform(),
        chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
        checkpoints=paths, test_MRR=quality, fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")),indent=2))


def micro(model, length, phase):
    torch.manual_seed(42)
    args = config(model,length)
    backward = phase == "forward_backward"
    x = torch.randn(32,length,64,device="mps",requires_grad=backward)
    mask = None
    if model == "Causal FFT-FMLP":
        layer = CausalFilterLayer(args)
        operation = layer
        mask = torch.ones(32,length,1,device="mps",dtype=torch.bool)
    elif model == "FMLP-Rec":
        layer = FilterLayer(args)
        operation = layer
    elif model == "FMLP-Rec --no_filters":
        layer = SelfAttention(args)
        operation = layer
        mask = torch.triu(torch.full((length,length),-10000.,device="mps"),diagonal=1)[None,None]
    else:
        layer = SASRecBlock(args)
        # Only the attention sublayer participates. Discard unused FFN parameters.
        del layer.ff_norm, layer.feed_forward
        operation = layer.mix
        mask = torch.ones(length,length,device="mps",dtype=torch.bool).tril()[None,None]
    layer.to("mps").train(backward)

    def call():
        if backward:
            layer.zero_grad(set_to_none=True)
            x.grad = None
            operation(x,mask)[:, -1, 0].mean().backward()
        else:
            with torch.inference_mode():
                operation(x,mask)

    torch.mps.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        memory_file = Path(tmp)/"memory.json"
        # Separate memory pass including first call, graph initialization and backward.
        with sample_mps_memory(memory_file, interval=0.0005):
            for _ in range(24):
                call()
                torch.mps.synchronize()
        memory = json.loads(memory_file.read_text())
    durations = []
    for repeat in range(REPEATS):
        torch.mps.synchronize()
        start = perf_counter()
        for _ in range(16):
            call()
        torch.mps.synchronize()
        durations.append((perf_counter()-start)*1000/16)
    if backward:
        assert x.grad.isfinite().all().item()
    return [dict(model=model,length=length,phase=phase,repeat=i+1,ms=ms,**memory)
            for i,ms in enumerate(durations)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",nargs=3,metavar=("MODEL","LENGTH","PHASE"))
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT / "toys")
    parser.add_argument("--out", type=Path, default=OUTPUT / "benchmark")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS required")
    if args.case:
        model, length, phase = args.case
        print(json.dumps(micro(model,int(length),phase)))
        return
    runs = {name: args.runs_dir / directory for name, directory in RUN_DIRS.items()}
    for name, folder in runs.items():
        if len(list(folder.glob("*.pt"))) != 1 or len(list(folder.glob("*-timing.csv"))) != 1:
            parser.error(f"{name}: expected one checkpoint and one training timing CSV in {folder}")
    args.out.mkdir(parents=True, exist_ok=True)
    train_targets(runs, args.out)
    inference(runs, args.out)
    cases = [(name,n,phase) for name in runs for n in LENGTHS for phase in ("forward","forward_backward")]
    random.Random(42).shuffle(cases)
    rows = []
    for name,n,phase in cases:
        out = subprocess.check_output([sys.executable,__file__,"--case",name,str(n),phase],text=True)
        rows.extend(json.loads(out))
        print(f"{name}, L={n}, {phase}",flush=True)
    save_rows("micro.csv",rows,args.out)


if __name__ == "__main__":
    main()
