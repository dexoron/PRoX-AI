import json
import math
import os
import resource
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

import train
from model import Config, PRESETS
from training.kernels import attention_backend, compile_model
from training.optimizers import set_lr
from training.profiler import Timer, profile_step


class FixedStream:
    """Replay the original 4-row sampler in order even when the micro-batch changes."""

    def __init__(self, data, group):
        self.data = data
        self.group = group
        self.buffers = np.empty((2, group, data.parts[0][1].seq_len), dtype=np.int64)
        self.cursor = group

    def batch_into(self, size, rng, x, y):
        if size % self.group == 0:
            for i in range(0, size, self.group):
                self.data.batch_into(self.group, rng, x[i:i+self.group], y[i:i+self.group])
        else:
            if self.group % size:
                raise ValueError("micro-batch must divide the sampling group")
            if self.cursor == self.group:
                self.data.batch_into(self.group, rng, *self.buffers)
                self.cursor = 0
            x[:], y[:] = self.buffers[:, self.cursor:self.cursor+size]
            self.cursor += size


def metadata(device):
    info = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "device": str(device)}
    if device.type == "cuda":
        info["device"] = torch.cuda.get_device_name(device)
        info["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0]
        info["free_start_bytes"] = torch.cuda.mem_get_info(device)[0]
    return info


def execute(args):
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and not args.allow_busy:
        processes = ET.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x"]))
        if any(p.findtext("type") == "C" and p.findtext("pid") != str(os.getpid())
               for p in processes.iter("process_info")):
            raise RuntimeError("GPU busy. Wait until other compute processes finish")
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required")
    info = metadata(device)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    config = dict(PRESETS[args.model], max_seq_len=args.seq_len)
    if args.tiny:
        config.update(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=128)
    cfg = Config(**config)
    args.stage, args.compact_adam, args.varlen = "pretrain", False, False
    args.grad_accum = args.batch_tokens // (args.seq_len * args.micro_batch)
    if args.grad_accum * args.seq_len * args.micro_batch != args.batch_tokens:
        raise ValueError("effective batch must divide exactly")
    data, vals = train.load_pretrain_data(args.data_dir, args.mix, args.seq_len, print)
    if len(data.parts) != len(args.mix.split(",")):
        raise ValueError("missing source in requested mixture")
    data.cache_in_ram(int(args.ram_cache_gb * 1024**3), print)
    requested_loss, fused_blocks = args.loss_backend, args.fused_blocks
    model, optimizer = train.build_model_and_optimizer(cfg, args, device, None, None)
    if requested_loss != args.loss_backend:
        raise RuntimeError(f"{requested_loss} unavailable")
    if fused_blocks and model.liger is None:
        raise RuntimeError("Liger unavailable")
    run_model = compile_model(model, args, device)
    if not args.no_compile and run_model is model:
        raise RuntimeError("Compile unavailable")
    rng = np.random.default_rng(args.seed)
    batches = train.BatchPrefetcher(FixedStream(data, args.sample_group), args.micro_batch,
                                    args.seq_len, rng, device, args.prefetch, args.overlap)
    timer = Timer(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    total = math.ceil(args.quality_tokens / args.batch_tokens) if args.quality_tokens else args.steps + args.warmup_steps
    samples = []
    validation = []
    args.model_name = args.model
    args.seq_schedule = args.token_budget = None

    def step(clock, index):
        set_lr(optimizer, args, train.lr_at(index, total, args))
        batches.timer = clock
        with attention_backend(args.attention):
            loss = train.train_step_packed(run_model, None, batches, args, device, clock)
        with clock.scope("clip"):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        with clock.scope("optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        return torch.stack((loss, norm))

    def validate():
        # Keep validation windows identical for all micro-batches.
        original = args.micro_batch
        args.micro_batch = args.sample_group
        try:
            return {k: train.evaluate(model, d, args, device, np.random.default_rng(0)) for k, d in vals.items()}
        finally:
            args.micro_batch = original

    def save():
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            args.training_state = train.capture_state(args, total * args.batch_tokens, batches, data, device)
            train.save(str(Path(tmp) / "ckpt.pt"), model, optimizer, total, total, args)

    try:
        timer.sync()
        start = time.perf_counter()
        first = step(timer, 0)
        timer.sync()
        startup = time.perf_counter() - start
        if not torch.isfinite(first).all():
            raise ValueError("nonfinite first step")
        if args.quality_tokens:
            samples.append(first)
        else:
            for i in range(1, args.warmup_steps):
                step(timer, i)
            timer.sync()
        timer.intervals.clear()
        if cuda:
            warmup_peak = torch.cuda.max_memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for i in range(1 if args.quality_tokens else args.warmup_steps, total):
            before = timer.stamp()
            samples.append(step(timer, i))
            timer.intervals["step"].append((before, timer.stamp()))
            if args.quality_tokens and ((i+1) % args.eval_every == 0 or i+1 == total):
                values = validate()
                validation.append({"tokens": (i+1)*args.batch_tokens,
                                   "seconds": time.perf_counter()-start+startup,
                                   "loss": float(np.mean(list(values.values()))), "sources": values})
        sync_ms = timer.sync()
        elapsed = time.perf_counter() - start
        metrics = torch.stack(samples).cpu().numpy()
        if not np.isfinite(metrics).all():
            raise ValueError("nonfinite loss or gradient")
        timings = timer.timings()
        times = np.array(timings.get("step", []))
        if args.quality_tokens:
            times = np.insert(times, 0, startup * 1000)
            elapsed += startup
        if cuda:
            peak = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            stats = torch.cuda.memory_stats(device)
            margin = info["free_start_bytes"] - max(warmup_peak, reserved)
            if margin < args.reserve_mib * 1024**2:
                raise RuntimeError(f"insufficient VRAM reserve: {margin/1024**2:.0f} MiB")
        else:
            peak = reserved = 0
            stats = {}
        row = dict(info, name=args.name, repeat=args.repeat, seed=args.seed, model=args.model,
                   params=model.num_params(), seq_len=args.seq_len, tokens=args.batch_tokens,
                   micro_batch=args.micro_batch, grad_accum=args.grad_accum, mix=args.mix,
                   optimizer=args.optimizer, compile_mode="eager" if args.no_compile else args.compile_mode,
                   fullgraph=args.fullgraph, loss_backend=args.loss_backend, head_chunk=args.head_chunk,
                   fused_blocks=args.fused_blocks, attention=args.attention, repeat_kv=args.repeat_kv,
                   overlap=args.overlap,
                   steps=len(samples), warmup=0 if args.quality_tokens else args.warmup_steps,
                   median_tok_s=float(np.median(args.batch_tokens * 1000 / times)),
                   mean_tok_s=len(samples)*args.batch_tokens/elapsed,
                   median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                   startup_s=startup, peak_allocated=peak, peak_reserved=reserved,
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   loss=float(metrics[-1, 0]), grad_norm=float(metrics[-1, 1]),
                   sync_ms=sync_ms, optimizer_ms=float(np.median(timings.get("optimizer", [0]))),
                   memory_stats=stats, step_ms=times.tolist(), losses=metrics[:, 0].tolist(),
                   norms=metrics[:, 1].tolist(), validation=validation,
                   tokens_processed=total * args.batch_tokens, wall_s=elapsed,
                   warmup_peak_reserved=warmup_peak if cuda else 0)
        if args.quality_tokens:
            hit = next((v for v in validation if v["loss"] <= args.target_loss), None)
            row["target_hit"] = hit
            row["val_loss"] = validation[-1]["loss"]
            row["tokens_to_target"] = hit["tokens"] if hit else None
            row["seconds_to_target"] = hit["seconds"] if hit else None
        if not args.no_compile:
            from torch._dynamo.utils import compilation_time_metrics, counters
            row["compile_s"] = sum(compilation_time_metrics.get("_compile.compile_inner", []))
            row["compile_metrics"] = dict(compilation_time_metrics)
            row["graph_breaks"] = dict(counters["graph_break"])
            row["unique_graphs"] = counters["stats"]["unique_graphs"]
        else:
            row["compile_s"] = 0.0
        if cuda:
            row["free_margin_bytes"] = margin
        if args.profile:
            path = Path(args.output) / f"{args.name}-{args.repeat}.profile.json"
            profile_step(path, device, model, lambda clock: step(clock, total-1), validate, save)
        return row
    finally:
        batches.close()
