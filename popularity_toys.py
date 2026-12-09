"""Evaluate train-only item popularity on the published Toys candidate sets."""
from pathlib import Path

import numpy as np


def main():
    data = Path(__file__).resolve().parent / "data"
    histories = [list(map(int, row.split())) for row in (data / "Toys_and_Games.txt").read_text().splitlines()]
    negatives = np.loadtxt(data / "Toys_and_Games_sample.txt", dtype=int)
    if not np.array_equal(negatives[:, 0], [row[0] for row in histories]):
        raise ValueError("Candidate rows are misaligned")
    counts = np.bincount([i for row in histories for i in row[1:-2]],
                         minlength=1 + max(max(row[1:]) for row in histories))
    negative_scores = counts[negatives[:, 1:]]
    ranks = np.arange(1, negative_scores.shape[1] + 2)
    for split, target in [("valid", -2), ("test", -1)]:
        positive_scores = counts[[row[target] for row in histories], None]
        first_rank = 1 + (negative_scores > positive_scores).sum(axis=1)
        last_rank = first_rank + (negative_scores == positive_scores).sum(axis=1)
        # Expected gain under uniform ordering inside a tie.
        def mean_gain(gain):
            cumulative = np.r_[0, np.cumsum(gain)]
            return ((cumulative[last_rank] - cumulative[first_rank - 1]) /
                    (last_rank - first_rank + 1)).mean()

        metrics = {}
        for k in (1, 5, 10):
            metrics[f"HR@{k}"] = mean_gain(ranks <= k)
            metrics[f"NDCG@{k}"] = mean_gain((ranks <= k) / np.log2(1 + ranks))
        metrics["MRR"] = mean_gain(1 / ranks)
        print(split, " ".join(f"{key}={value:.4f}" for key, value in metrics.items()))


if __name__ == "__main__":
    main()
