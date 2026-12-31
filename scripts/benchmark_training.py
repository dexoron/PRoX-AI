"""Isolated trials on the prepared pretraining mixture. No training checkpoints are read or written."""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train import add_training_options
from training.benchmark import execute
from training.kernels import MODES


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    add_training_options(p)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--model", default="ferrum")
    p.add_argument("--data-dir", default="data/ferrum")
    p.add_argument("--mix")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-tokens", type=int, default=32768)
    p.add_argument("--sample-group", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--ram-cache-gb", type=float, default=4)
    p.add_argument("--prefetch", type=int, default=8)
    p.add_argument("--reserve-mib", type=int, default=768)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--tiny", action="store_true", help="CPU functional tests only")
    p.add_argument("--suite", choices=["baseline", "single", "tune", "full", "quality"], default="baseline")
    p.add_argument("--quality-tokens", type=int, default=0)
    p.add_argument("--target-loss", type=float, default=4.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("benchmarks"))
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return args
    if args.tiny and not (args.smoke and args.device == "cpu"):
        p.error("--tiny requires --smoke --device cpu")
    if args.device == "cpu":
        args.no_compile = True
        if args.suite in ("full", "tune"):
            p.error("GPU suites require --device cuda")
    if args.suite == "quality" and (args.quality_tokens <= args.batch_tokens or args.smoke):
        p.error("quality requires --quality-tokens above one effective batch and no --smoke")
    if args.suite != "quality" and args.quality_tokens:
        p.error("--quality-tokens requires --suite quality")
    if min(args.micro_batch, args.sample_group, args.seq_len, args.batch_tokens,
           args.eval_every, args.eval_batches, args.head_chunk) <= 0 or args.reserve_mib < 0:
        p.error("invalid batch, sequence length, evaluation interval or memory reserve")
    if args.batch_tokens % (args.sample_group * args.seq_len):
        p.error("sample group must divide effective batch")
    if args.batch_tokens % (args.micro_batch * args.seq_len):
        p.error("micro-batch must divide effective batch")
    args.mix = args.mix or (Path(args.data_dir) / "mix.txt").read_text().strip()
    args.steps, args.warmup_steps, args.repeats = (2, 1, 1) if args.smoke else (100, 21, 3)
    args.output.mkdir(parents=True, exist_ok=True)
    args.output = tempfile.mkdtemp(prefix="run-", dir=args.output)
    return args


def run_trial(args, name, repeat, settings):
    root = Path(args.output)
    path = root / f"{name}-{repeat}.json"
    config = vars(args) | settings | {"name": name, "repeat": repeat, "worker": None}
    path.write_text(json.dumps(config))
    env = os.environ.copy()
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if args.profile:
        env.setdefault("TORCH_LOGS", "graph_breaks,recompiles,perf_hints")
    with path.with_suffix(".log").open("w") as log:
        proc = subprocess.run([sys.executable, __file__, "--worker", str(path)],
                              env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        reason = path.with_suffix(".log").read_text().splitlines()[-1:]
        return {"name": name, "repeat": repeat, "error": str(reason)}
    return json.loads(path.read_text())


def report(args, rows):
    root = Path(args.output)
    valid = [r for r in rows if "error" not in r]
    baseline = {r["repeat"]: r["median_tok_s"] for r in valid if r["name"] == "baseline"}
    for row in valid:
        if row["repeat"] in baseline:
            row["speedup"] = row["median_tok_s"] / baseline[row["repeat"]]
    (root / "results.json").write_text(json.dumps(rows, indent=2))
    fields = sorted({k for r in rows for k, v in r.items() if not isinstance(v, (list, dict))})
    with (root / "results.csv").open("w") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# " + ("Smoke" if args.smoke else args.suite) + " / " + args.device,
             "", "| Trial | Runs | tok/s | Step ms | p95 ms | Peak MiB | Speedup |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in dict.fromkeys(r["name"] for r in rows):
        trials = [r for r in valid if r["name"] == name]
        if len(trials) != args.repeats:
            lines.append(f"| {name} | {len(trials)} | incomplete | | | | |")
            continue
        def median(key):
            return statistics.median(r.get(key, 0) for r in trials)
        speedup = f"{median('speedup'):.3f}" if len(baseline) == args.repeats else "—"
        lines.append(f"| {name} | {len(trials)} | {median('median_tok_s'):.0f} | "
                     f"{median('median_ms'):.2f} | {median('p95_ms'):.2f} | "
                     f"{median('peak_reserved')/2**20:.0f} | {speedup} |")
    (root / "results.md").write_text("\n".join(lines) + "\n")


def suite(args):
    rows = []

    def trial(name, **settings):
        rates = []
        for i in range(args.repeats):
            print(f"{name} {i+1}/{args.repeats}", flush=True)
            row = run_trial(args, name, i, settings)
            rows.append(row)
            report(args, rows)
            if "error" in row:
                print(row["error"], flush=True)
                return 0
            rates.append(row["median_tok_s"])
        return statistics.median(rates)

    if args.suite == "single":
        return trial("single")
    base = dict(no_compile=True, optimizer="adamw", attention="auto", repeat_kv=False,
                fused_blocks=False, loss_backend="chunked", head_chunk=1024, fullgraph=False,
                grad_checkpoint=False, overlap=False)
    score = trial("baseline", **base)
    if not score or args.suite == "baseline":
        return score
    if args.suite == "quality":
        return trial("muon", **(base | {"optimizer": "muon"}))
    compiled = base | {"no_compile": False}
    best = base
    for mode in MODES:
        candidate = compiled | {"compile_mode": mode}
        rate = trial(mode, **candidate)
        if rate > score:
            best, score = candidate, rate
    candidate = compiled | {"fullgraph": True}
    rate = trial("fullgraph", **candidate)
    if rate > score:
        best, score = candidate, rate
    batch_base = best
    for batch in (1, 2, 4, 8, 16, 32):
        if args.batch_tokens % (batch * args.seq_len):
            continue
        candidate = batch_base | {"micro_batch": batch}
        rate = trial(f"batch-{batch}", **candidate)
        if rate > score:
            best, score = candidate, rate
    if args.suite == "full":
        variants = {
            "full-ce": {"loss_backend": "full"},
            "liger-ce": {"loss_backend": "liger"},
            "cce": {"loss_backend": "cce"},
            "liger-blocks": {"fused_blocks": True},
            "flash": {"attention": "flash"},
            "cudnn": {"attention": "cudnn"},
            "efficient": {"attention": "efficient", "repeat_kv": True},
            "repeat-kv": {"repeat_kv": True},
            "overlap": {"overlap": True},
        }
        comparison = best
        for name, changes in variants.items():
            candidate = comparison | changes
            if name in ("liger-ce", "cce"):
                candidate.update(no_compile=True, fullgraph=False)
            rate = trial(name, **candidate)
            if rate > score:
                best, score = candidate, rate
        for name, changes in variants.items():
            if all(best.get(key) == value for key, value in changes.items()):
                continue
            candidate = best | changes
            if name in ("flash", "cudnn"):
                candidate["repeat_kv"] = False
            if name in ("liger-ce", "cce"):
                candidate.update(no_compile=True, fullgraph=False)
            if candidate == comparison | changes:
                continue
            rate = trial("combined-" + name, **candidate)
            if rate > score:
                best, score = candidate, rate
        trial("muon", **(base | {"optimizer": "muon"}))
        trial("muon-best", **(best | {"optimizer": "muon"}))
    return trial("best", **best)


if __name__ == "__main__":
    args = arguments()
    if args.worker:
        trial_args = argparse.Namespace(**json.loads(args.worker.read_text()))
        result = execute(trial_args)
        args.worker.write_text(json.dumps(result, indent=2))
    else:
        print(args.output, flush=True)
        sys.exit(0 if suite(args) else 1)
