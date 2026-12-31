# PRoX Benchmark v3

Inference-only benchmark for the supplied PRoX-AI model implementation. No changes
to training, checkpoint files, tokenizer or model architecture. Linux + bubblewrap
are required to execute generated code.

## Installation

Extract the archive into the PRoX-AI project's `benchmarks/` directory, beside
`prox_benchmark_v2/`. Run commands from the project root using its existing uv
environment. Install bubblewrap if needed: `sudo pacman -S bubblewrap`.

Datasets:
- FerrumBasic: 6 original exercises (the manual tests).
- FerrumEasy: 24 local exercises.
- FerrumCustom: 24 local exercises.
- HumanEval: 164 exercises, from https://github.com/openai/human-eval.
  The original gzip is reused from the v2 datasets folder if present.
  Otherwise run `uv run python benchmarks/prox_benchmark_v3/benchmark.py --prepare`.
  The included three JSON datasets are unchanged from v2.

## Verify

```bash
uv run python benchmarks/prox_benchmark_v3/benchmark.py --test-local
uv run python benchmarks/prox_benchmark_v3/benchmark.py --self-test --datasets basic easy custom
uv run python benchmarks/prox_benchmark_v3/benchmark.py \
    --ckpt checkpoints/ferrum/pretrain-fresh-86THcz/snapshots/step_00021363.pt \
    --device gpu --datasets basic --verify-engine
```

The last command checks prefill and subsequent decode logits with unequal-length
prompts against the original `model.forward`. It does not execute generated code.
Do not use the fast engine for scoring if parity fails. Use `--engine stock --batch-size 1` instead: it calls the project's original model.stream directly while still loading the checkpoint only once. Stock and fast outputs are separate protocols.

## Run

```bash
uv run python benchmarks/prox_benchmark_v3/benchmark.py \
    --ckpt checkpoints/ferrum/pretrain-fresh-86THcz/snapshots/step_00021363.pt \
    --datasets humaneval --device gpu --batch-size 4 --max-tokens 512
```

Try batch sizes 4 and 8 on the RTX 4060, using the same subset and checkpoint to
compare actual reported generation tok/s. Reduce batch size on CUDA OOM.
`--limit 12` gives a quick pilot, not a full HumanEval score.

`--early-stop` optionally stops generation after the first complete function and
subsequent top-level code are detected (checked every 8 tokens).
It changes the benchmark protocol. Use the same options for all snapshots.
`--temperature 0` uses greedy decoding; default temperature is 0.2.
Defaults: GPU batch 4, CPU batch 1, two sandbox workers, four torch CPU threads,
seed 42, max 256 new tokens. A timeout is a per-batch wall-time check, not a way
to forcibly interrupt a hung CUDA kernel.

Omit `--ckpt` and specify `--checkpoint-dir` to evaluate all snapshots.
Repeat the exact same command to resume; completed batches are retained.
The report is written atomically after each batch, and CSV is updated only after
a complete dataset evaluation. A checkpoint hash guards against accidental reuse.
Do not run two v3 instances writing to the same checkpoint directory.

## What's faster

- One checkpoint load per snapshot, shared across every requested dataset.
- Batched prompts (grouped by token length), explicit padding mask and RoPE.
- Preallocated KV caches; no repeated concatenation of the growing cache.
- Top-k compact sampling, fixed per-task random streams; one host transfer per token.
- No per-token decoding unless optional early stopping is enabled.
- Parallel isolated Python tests, no model loading in each test process.

GPU uses BF16 autocast, CPU uses FP32, as in the original chat.py. The checkpoints
remain unchanged. This implementation uses only project dependencies, PyTorch,
tokenizers and standard Python.

## Results and comparability

The CSV columns remain `step,accuracy,passed,total,syntax_accuracy`.
If the canonical `benchmark_FerrumBasic.txt` (etc.) is already used by v2 or
another configuration, v3 creates a separate `benchmark_FerrumBasic_v3_<hash>.txt`
instead. Existing files are never archived or removed by the script.
Load these new files in the dashboard's benchmark file picker. The companion
`.meta.json` records the protocol. Per-task completions, failure reasons,
checkpoint hash, and generation timing are in `benchmark_details_v3/`.

V3 is NOT exactly comparable with v2: HumanEval retains its original prompt,
the first-function extraction no longer splits Markdown inside the given prompt,
sampling is seeded per task, compact top-k tie handling differs, and batch
floating-point order can differ. The early-stop option is another protocol
change. Re-evaluate old snapshots with the same v3 options for a consistent curve.
A single generated solution per task is evaluated (one sample, not pass@k).
No syntax or logical errors in candidates are repaired.

The sandbox is not a guarantee against deliberately adversarial code; it
isolates network, host project and home, and applies resource limits. It refuses
to fall back to running generated code on the host. For untrusted adversarial
models use a dedicated VM/container as an additional security boundary.

## Validation status

Local parser, dataset AST and output tests pass. Python compilation passes.
The authoring environment lacked PyTorch and could not create bubblewrap
namespaces, so actual CUDA/CPU model parity, sandbox reference runs, throughput
and VRAM must be checked on the target machine using the commands above.
