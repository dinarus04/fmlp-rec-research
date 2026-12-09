"""Run three validation trials and test the winning calendar grid once."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import time_ns

PROJECT = Path(__file__).resolve().parents[1]


def run_model(directory, days, flags, log_name, device):
    command = [sys.executable, "-u", "main.py", "--data_name", "Toys_and_Games", "--device", device,
               "--seed", "42", "--time_mode", "grid", "--grid_days", str(days), "--output_dir",
               str(directory), *flags]
    with (directory / log_name).open("x") as log:
        subprocess.run(command, cwd=PROJECT, env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"},
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new or previously interrupted sweep directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    (PROJECT / "output").mkdir(exist_ok=True)
    root = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="grid-toys-seed42-", dir=PROJECT / "output"))
    root.mkdir(exist_ok=True, parents=True)
    print(root, flush=True)
    trials = {}
    for days in (7, 16, 24):
        directory = root / f"grid{days}"
        directory.mkdir(exist_ok=True)
        summaries = list(directory.glob("*-validation.json"))
        if not summaries:
            log_name = f"train-{time_ns()}.log"
            run_model(directory, days, ["--validation_only"], log_name, args.device)
            summaries = list(directory.glob("*-validation.json"))
        summary_file, = summaries
        trials[days] = json.loads(summary_file.read_text())
        if not (directory / (trials[days]["checkpoint"] + ".pt")).exists():
            raise FileNotFoundError(trials[days]["checkpoint"])
        print(days, trials[days], flush=True)
    winner = max(trials, key=lambda days: (trials[days]["best_validation_score"], -days))
    selection = {"criterion": "maximum unrounded validation MRR; smaller step breaks an exact tie",
                 "selected_days": winner, "trials": trials}
    (root / "selection.json").write_text(json.dumps(selection, indent=2))
    directory = root / f"grid{winner}"
    if not (root / "test.json").exists():
        # A fresh file allows recovery after a failed evaluation.
        test_log = f"test-{time_ns()}.log"
        run_model(directory, winner, ["--do_eval", "--load_model", trials[winner]["checkpoint"]], test_log, args.device)
        metrics = ast.literal_eval((directory / test_log).read_text().splitlines()[-1])
        (root / "test.json").write_text(json.dumps(metrics, indent=2))
    print("Selected", winner, (root / "test.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
