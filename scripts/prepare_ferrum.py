import gzip
import random

from huggingface_hub import HfFileSystem
import argparse
import ast
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer


parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=float, default=1.0)
args = parser.parse_args()

OUT = Path("data/ferrum")
OUT.mkdir(parents=True, exist_ok=True)

tokenizer = Tokenizer.from_file("data/tokenizer.json")
tokenizer.no_truncation()
tokenizer.no_padding()

SOURCES = [
    ("pep", "common-pile/python_enhancement_proposals_filtered", None, 10_000_000),
    ("code", "common-pile/stackv2_edu_filtered", None, 200_000_000),
    ("qa", "common-pile/stackexchange_filtered", None, 30_000_000),
    ("edu", "HuggingFaceTB/cosmopedia", "web_samples_v1", 20_000_000),
    ("chat", "HuggingFaceTB/smoltalk", "all", 10_000_000),
]

TOPICS = re.compile(
    r"\b(python|algorithm|programming|"
    r"data structure|computer science|"
    r"recursion|sorting|complexity|"
    r"mathematics|numpy|pandas|pytest)\b",
    re.IGNORECASE,
)

SECRETS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"ghp_[A-Za-z0-9]{30,}|"
    r"AKIA[A-Z0-9]{16}",
)

seen = set()
manifest = {}


def extract(name, row):
    if name == "chat":
        return "\n".join(
            f"{m.get('role', '')}: {m.get('content', '')}"
            for m in row.get("messages", [])
        )

    text = row.get("text") or row.get("content") or ""

    if not isinstance(text, str):
        return None

    if name == "code":
        metadata = row.get("metadata") or {}

        if metadata.get("language") != "Python":
            return None

        if metadata.get("is_generated"):
            return None

        if metadata.get("is_vendor"):
            return None

        if metadata.get("license_type") != "permissive":
            return None

        score = row.get("int_score", 0)

        if score is None or score < 2:
            return None

        if len(text) > 200_000:
            return None

    elif name in ("qa", "edu"):
        if not TOPICS.search(text):
            return None

    return text


def stream_code(repo):
    fs = HfFileSystem()

    # Only Python shards: 0073–0084.
    files = [f"datasets/{repo}/stack-edu-{i:04d}.json.gz" for i in range(73, 85)]

    random.Random(42).shuffle(files)

    print(
        f"[code] Found {len(files)} Python shards",
        flush=True,
    )

    for index, path in enumerate(files, 1):
        print(
            f"[code] Reading shard {index}/{len(files)}: {path.rsplit('/', 1)[-1]}",
            flush=True,
        )

        scanned = 0
        accepted = 0

        try:
            with fs.open(
                path,
                "rb",
                block_size=16 * 1024 * 1024,
            ) as remote:
                with gzip.GzipFile(fileobj=remote) as stream:
                    for line in stream:
                        scanned += 1

                        if scanned % 10000 == 0:
                            print(
                                f"[code] scanned={scanned:,} python={accepted:,}",
                                flush=True,
                            )

                        if len(line) > 2_000_000:
                            continue

                        try:
                            row = json.loads(line)
                        except (json.JSONDecodeError, UnicodeError):
                            continue

                        if not isinstance(row, dict):
                            continue

                        metadata = row.get("metadata") or {}

                        if metadata.get("language") != "Python":
                            continue

                        accepted += 1
                        yield row

        except Exception as exc:
            print(
                f"[code] Shard skipped: {exc}",
                flush=True,
            )

        print(
            f"[code] Shard finished: scanned={scanned:,}, python={accepted:,}",
            flush=True,
        )


def prepare(name, repo, config, target):
    target = int(target * args.scale)
    val_target = max(50_000, min(500_000, target // 100))

    train_path = OUT / f"pt_{name}_train.bin"
    val_path = OUT / f"pt_{name}_val.bin"
    done_path = OUT / f"{name}.done.json"

    if done_path.exists() and train_path.exists() and val_path.exists():
        info = json.loads(done_path.read_text())
        if info["target"] == target:
            print(f"[{name}] Already prepared", flush=True)
            return info

    if name == "code":
        dataset = stream_code(repo)
    else:
        dataset = load_dataset(
            repo,
            config,
            split="train",
            streaming=True,
        )

        dataset = dataset.shuffle(
            seed=42,
            buffer_size=1000,
        )

    counts = {"train": 0, "val": 0}
    documents = 0

    train_tmp = train_path.with_suffix(".tmp")
    val_tmp = val_path.with_suffix(".tmp")

    with train_tmp.open("wb") as train, val_tmp.open("wb") as val:
        for row in dataset:
            text = extract(name, row)

            if not text or len(text) < 100:
                continue

            if SECRETS.search(text):
                continue

            digest = hashlib.blake2b(
                text.encode("utf-8"),
                digest_size=16,
            ).digest()

            if digest in seen:
                continue

            seen.add(digest)

            ids = tokenizer.encode(text, add_special_tokens=False).ids

            if len(ids) < 32:
                continue

            tokens = np.asarray(ids + [0], dtype=np.uint16)

            is_val = int.from_bytes(digest[:4], "little") % 100 == 0

            if is_val:
                if counts["val"] >= val_target:
                    continue
                tokens.tofile(val)
                counts["val"] += len(tokens)
            else:
                if counts["train"] >= target:
                    continue

                tokens.tofile(train)
                counts["train"] += len(tokens)

            documents += 1

            if documents % 2000 == 0:
                print(
                    f"[{name}] docs={documents:,} "
                    f"train={counts['train']:,}/{target:,} "
                    f"val={counts['val']:,}",
                    flush=True,
                )

            if counts["train"] >= target and counts["val"] >= val_target:
                break

    if min(counts.values()) < 2048:
        raise RuntimeError(f"Not enough data: {name}: {counts}")

    if name == "code" and counts["train"] < target * 0.9:
        raise RuntimeError(
            f"Insufficient Python corpus: {counts['train']:,}/{target:,} tokens"
        )

    os.replace(train_tmp, train_path)
    os.replace(val_tmp, val_path)

    info = {
        "repo": repo,
        "target": target,
        "documents": documents,
        **counts,
    }

    done_path.write_text(json.dumps(info, indent=2))

    print(f"[{name}] Finished: {info}", flush=True)

    return info


for source in SOURCES:
    name = source[0]

    try:
        manifest[name] = prepare(*source)
    except Exception as exc:
        print(f"[{name}] ERROR: {exc}", flush=True)

if "code" not in manifest:
    raise SystemExit("Required code dataset is missing")

total = sum(v["train"] for v in manifest.values())

if total < 10_000_000:
    raise SystemExit("Not enough training tokens")

(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

(OUT / "mix.txt").write_text(",".join(f"{name}=1" for name in manifest))

print(f"Total training tokens: {total:,}", flush=True)
print("Ferrum dataset ready", flush=True)
