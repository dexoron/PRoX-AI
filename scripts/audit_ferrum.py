"""Read-only sample of prepared documents and token windows for dataset experiments."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(path, seed, windows, length):
    data = np.memmap(path, mode="r", dtype=np.uint16)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(data) - length, windows)
    docs = set()
    offsets = set()
    repeats = count = invalid = 0
    diversity = []
    for pos in starts:
        tokens = data[pos:pos + length]
        invalid += int((tokens >= 32768).sum())
        diversity.append(len(np.unique(tokens)))
        boundaries = np.flatnonzero(tokens == 0)
        for start, end in zip(boundaries, boundaries[1:]):
            if end - start < 64 or pos + start in offsets:
                continue
            offsets.add(pos + start)
            digest = hashlib.blake2b(tokens[start + 1:end], digest_size=16).digest()
            repeats += digest in docs
            docs.add(digest)
            count += 1
    return dict(tokens=len(data), invalid=invalid, median_unique=float(np.median(diversity)),
                complete_docs=count, repeated_docs=repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ferrum"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--windows", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=1024)
    args = parser.parse_args()
    if args.windows <= 0 or args.seq_len <= 0:
        parser.error("windows and seq-len must be positive")
    result = {}
    for item in (args.data_dir / "mix.txt").read_text().strip().split(","):
        key, weight = item.split("=")
        path = args.data_dir / f"pt_{key}_train.bin"
        result[key] = audit(path, args.seed, args.windows, args.seq_len)
        result[key]["weighted_tokens"] = result[key]["tokens"] * float(weight)
    total = sum(v["weighted_tokens"] for v in result.values())
    for item in result.values():
        item["probability"] = item["weighted_tokens"] / total
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
