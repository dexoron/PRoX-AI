import gc
import argparse
import json
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-size", type=int, default=10_000)
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/distill"))

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "HuggingFaceTB/smoltalk",
        "all",
        split="train",
        streaming=True,
    )

    dataset = dataset.shuffle(
        seed=args.seed,
        buffer_size=10_000,
    )

    samples = iter(dataset)
    seen = set()

    for split, size in (
        ("validation", args.val_size),
        ("train", args.train_size),
    ):
        path = args.out / f"{split}.jsonl"
        count = 0

        with path.open("w", encoding="utf-8") as file:
            while count < size:
                sample = next(samples)
                messages = sample.get("messages")

                if not messages:
                    continue

                if not any(
                    m["role"] == "assistant" and m["content"].strip() for m in messages
                ):
                    continue

                line = json.dumps(
                    {"messages": messages},
                    ensure_ascii=False,
                )

                if line in seen:
                    continue

                seen.add(line)
                file.write(line + "\n")
                count += 1

                if count % 1000 == 0:
                    print(f"{split}: {count}/{size}")

        print(f"Saved {count} samples to {path}")

        del samples
        del dataset
        gc.collect()


if __name__ == "__main__":
    main()
