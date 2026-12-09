"""Fetch the published Toys files and align optional Amazon review timestamps."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from shutil import copyfileobj

DATA = Path(__file__).resolve().parent / "data"
NAME = "Toys_and_Games"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
FILES = {
    NAME + ".txt": ("1HGPoAifq_Xq0ntvdDs1QDSsu5iaH37ue",
                    "176c680c688d497598c4a89a03b402c0fe78d795e5db335c2e78dd5f2d778a3f"),
    NAME + "_sample.txt": ("1KV88HZUC0fA-o9V9H_kKgNf2-isWkxiM",
                           "2dce0d8e46e479b144fdf8bd8dd1094b868a3ae391a178ff8657d12305a0af60"),
}
REVIEWS = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Toys_and_Games_5.json.gz"
REVIEWS_SHA = "f9f0cc56ad6b5de15a1b0dd1c07fcfc9e7367efc73481f5d94d8065f91149286"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {path}")


def fetch(path, url, expected):
    if path.exists():
        verify(path, expected)
        return
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with urlopen(url, timeout=120) as response, staged.open("wb") as stream:
            copyfileobj(response, stream)
        verify(staged, expected)
        staged.replace(path)


def align(reviews, data, name=NAME):
    users = defaultdict(list)
    with gzip.open(reviews, "rt") as source:
        for line in source:
            row = json.loads(line)
            users[row["reviewerID"]].append((row["unixReviewTime"], row["asin"]))
    item_ids = {}
    output = data / (name + "_timestamps.txt")
    with TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / output.name
        with (data / (name + ".txt")).open() as sequences, staged.open("w") as timestamps:
            for uid, (line, events) in enumerate(zip(sequences, users.values(), strict=True), 1):
                events.sort(key=lambda event: event[0])  # stable for same-day reviews
                ids = [item_ids.setdefault(asin, len(item_ids) + 1) for _, asin in events]
                if [uid, *ids] != list(map(int, line.split())):
                    raise ValueError(f"Sequence mismatch for user {uid}")
                print(uid, *(t for t, _ in events), file=timestamps)
        staged.replace(output)
    print(f"Aligned all {len(users)} histories to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-time", action="store_true", help="also create timestamp sequences")
    parser.add_argument("--reviews", type=Path, help="use a local copy of the raw 2014 5-core archive")
    parser.add_argument("--dataset", choices=(NAME, "Beauty"), default=NAME)
    args = parser.parse_args()
    if args.dataset == "Beauty":
        checksum = "e5925ec99023f1dc9c7d3dff7ef34cfeacd40d1b981b5525e1e4ba9c8abc18fe"
        with TemporaryDirectory() as tmp:
            archive = args.reviews or Path(tmp) / "reviews_Beauty_5.json.gz"
            if args.reviews:
                verify(archive, checksum)
            else:
                fetch(archive, REVIEWS.replace(NAME, "Beauty"), checksum)
            align(archive, DATA, "Beauty")
        return
    DATA.mkdir(exist_ok=True)
    for name, (file_id, checksum) in FILES.items():
        fetch(DATA / name, DRIVE + file_id, checksum)
    print("Verified author sequences and the 99-negative candidate sets.")
    if args.reviews:
        verify(args.reviews, REVIEWS_SHA)
        align(args.reviews, DATA)
    elif args.with_time:
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "reviews.json.gz"
            fetch(archive, REVIEWS, REVIEWS_SHA)
            align(archive, DATA)


if __name__ == "__main__":
    main()
