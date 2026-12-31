import argparse
import contextlib
import errno
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from common import DATASETS_PATH, EOT, MODEL_CHOICES, default_pretrain_mix, load_datasets_config, load_tokenizer, resolve_model
from model import PRESETS, Config, PRoXAI, rope_tables
from training.kernels import MODES, BACKENDS, attention_backend, compile_model, configure
from training.optimizers import MuonAdamW, set_lr
from training.schedule import SequenceSchedule

STAGE_DEFAULTS = {
    "pretrain": {"batch_tokens": 131072, "lr": 8e-4, "warmup": 500, "weight_decay": 0.1, "epochs": 1.0, "eval_every": 250},
    "sft": {"batch_tokens": 65536, "lr": 3e-4, "warmup": 100, "weight_decay": 0.0, "epochs": 2.0, "eval_every": 250},
    "context_8k": {"batch_tokens": 65536, "lr": 6e-5, "warmup": 30, "weight_decay": 0.01, "epochs": 1.0, "steps": 160, "seq_len": 8192, "rope_theta": 500000.0, "eval_every": 40},
    "wiki_sft": {"batch_tokens": 24576, "lr": 7e-5, "warmup": 45, "weight_decay": 0.01, "epochs": 1.0, "steps": 900, "eval_every": 150},
}


def add_training_options(p):
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-weight-decay", type=float, default=0.1)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--muon-adjust-lr", choices=["original", "match_rms_adamw"], default="original")
    p.add_argument("--compile-mode", choices=MODES, default="default")
    p.add_argument("--fullgraph", action="store_true")
    p.add_argument("--loss-backend", choices=["chunked", "full", "liger", "cce"], default="chunked")
    p.add_argument("--head-chunk", type=int, default=1024)
    p.add_argument("--fused-blocks", action="store_true")
    p.add_argument("--attention", choices=["auto", *BACKENDS], default="auto")
    p.add_argument("--repeat-kv", action="store_true")
    p.add_argument("--overlap", action="store_true", help="prefetch the next batch on a CUDA copy stream")
    p.add_argument("--no-compile", action="store_true")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def snapshot_steps(value):
    return frozenset(positive_int(item) for item in value.split(","))


def get_args():
    p = argparse.ArgumentParser()
    add_training_options(p)
    p.add_argument("--stage", choices=["pretrain", "sft", "context_8k", "wiki_sft"], required=True)
    p.add_argument("--model", choices=MODEL_CHOICES, default="quartz")
    p.add_argument("--datasets", default=DATASETS_PATH)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--rope-theta", type=float, default=None)
    p.add_argument("--varlen", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--compact-adam", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--mix", default=None)
    p.add_argument("--restart", action="store_true")
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--batch-tokens", type=int, default=None)
    p.add_argument("--lr", "--adamw-lr", type=float, default=None)
    p.add_argument("--seq-schedule", help="token_offset:seq_len:micro_batch:grad_accum,...")
    p.add_argument("--keep-checkpoints", type=int, default=1)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--tokens", type=float, default=0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--snapshot-steps", type=snapshot_steps, default=frozenset(),
                   help="comma-separated positive steps for permanent snapshots")
    p.add_argument("--snapshot-every", type=positive_int, help="also save a permanent snapshot every N steps")
    p.add_argument("--snapshot-weights-only", action="store_true",
                   help="omit optimizer and training state from permanent snapshots")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--ram-cache-gb", type=float, default=None)
    p.add_argument("--prefetch", type=int, default=64)
    p.add_argument("--sync-save", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    if args.head_chunk < 1 or args.keep_checkpoints < 1 or args.prefetch < 0:
        p.error("head-chunk and keep-checkpoints must be positive, prefetch must be nonnegative")
    if args.optimizer == "muon" and args.compact_adam:
        p.error("Muon is incompatible with --compact-adam")
    if args.seq_schedule and args.stage != "pretrain":
        p.error("--seq-schedule requires pretrain")
    args.model, args.model_name = resolve_model(args.model)
    user_set_budget = args.steps is not None or args.tokens > 0 or args.epochs is not None
    if args.stage == "pretrain" and args.model == "quartz":
        if args.lr is None:
            args.lr = 5e-4
        if args.warmup is None:
            args.warmup = 1000
    elif args.stage == "wiki_sft" and args.model == "fluorite":
        if args.lr is None:
            args.lr = 3e-5
        if args.warmup is None:
            args.warmup = 20
        if not user_set_budget:
            args.steps = 450
    for k, v in STAGE_DEFAULTS[args.stage].items():
        if k == "steps" and user_set_budget:
            continue
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.steps is None:
        args.steps = 0
    if args.stage == "pretrain" and args.mix is None:
        args.mix = default_pretrain_mix(load_datasets_config(args.datasets), args.model)
    base = os.path.join("checkpoints", args.model)
    data_suffix = {"context_8k": "_8k", "wiki_sft": "_wiki"}.get(args.stage, "")
    args.data_dir = args.data_dir or os.path.join("data", args.model + data_suffix)
    args.out_dir = args.out_dir or os.path.join(base, args.stage)
    if args.init is None:
        if args.stage == "sft":
            args.init = os.path.join(base, "pretrain", "final.pt")
        elif args.stage == "context_8k":
            args.init = os.path.join(base, "sft", "final.pt")
        elif args.stage == "wiki_sft":
            c8k = os.path.join(base, "context_8k", "final.pt")
            args.init = c8k if (args.model == "quartz" and os.path.exists(c8k)) else os.path.join(base, "sft", "final.pt")
    return args


def available_ram_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return 0


class PretrainData:
    def __init__(self, path, seq_len):
        self.path = path
        self.seq_len = seq_len
        self.size_bytes = os.path.getsize(path)
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.n = len(self.data)
        if self.n <= seq_len + 1:
            raise ValueError(f"{path} has only {self.n} tokens, need > {seq_len + 1}")
        self.in_ram = False

    def __len__(self):
        return self.n

    def load_to_ram(self):
        if not self.in_ram:
            self.data = np.fromfile(self.path, dtype=np.uint16)
            self.in_ram = True

    def batch_into(self, size, rng, x_out, y_out):
        starts = rng.integers(0, self.n - self.seq_len, size)
        data = self.data
        L = self.seq_len
        for i, s in enumerate(starts):
            s = int(s)
            x_out[i] = data[s:s + L]
            y_out[i] = data[s + 1:s + L + 1]


class MixtureData:
    def __init__(self, parts):
        self.parts = parts
        sizes = np.array([len(d) * e for _, d, e in parts], dtype=np.float64)
        self.planned = sizes.sum()
        self.probs = sizes / self.planned

    def __len__(self):
        return int(self.planned)

    def describe(self):
        return ", ".join(f"{name} {len(d) / 1e9:.2f}B x{e:g} ({p:.0%})" for (name, d, e), p in zip(self.parts, self.probs))

    def cache_in_ram(self, budget_bytes, log):
        if budget_bytes <= 0:
            log("ram cache: disabled (using persistent memmap)")
            return 0
        ranked = sorted(
            zip(self.parts, self.probs),
            key=lambda item: item[1] / max(1, item[0][1].size_bytes),
            reverse=True,
        )
        used = 0
        cached, mapped = [], []
        for (name, d, _), _ in ranked:
            if used + d.size_bytes <= budget_bytes:
                d.load_to_ram()
                used += d.size_bytes
                cached.append(f"{name} ({d.size_bytes / 1024**3:.2f} GiB)")
            else:
                mapped.append(f"{name} ({d.size_bytes / 1024**3:.2f} GiB)")
        msg = f"ram cache: {used / 1024**3:.2f} GiB / {budget_bytes / 1024**3:.2f} GiB budget"
        if cached:
            msg += f" | RAM: {', '.join(cached)}"
        if mapped:
            msg += f" | memmap: {', '.join(mapped)}"
        log(msg)
        return used

    def batch_into(self, size, rng, x_out, y_out):
        offset = 0
        for (_, d, _), c in zip(self.parts, rng.multinomial(size, self.probs)):
            c = int(c)
            if c:
                d.batch_into(c, rng, x_out[offset:offset + c], y_out[offset:offset + c])
                offset += c


def detect_varlen_sft(data_dir):
    meta_path = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if "varlen" in meta:
            return bool(meta["varlen"])
    prefix = os.path.join(data_dir, "sft_train")
    idx_path = prefix + "_idx.npy"
    bin_path = prefix + ".bin"
    if not (os.path.exists(idx_path) and os.path.exists(bin_path)):
        return False
    starts = np.load(idx_path)
    n_toks = os.path.getsize(bin_path) // 2
    return len(starts) >= 2 and int(starts[-1]) == n_toks


class _SFTBase:
    label = "sft"

    def __init__(self, prefix, seq_len):
        self.prefix = prefix
        self.seq_len = seq_len
        self.size_bytes = os.path.getsize(prefix + ".bin") + os.path.getsize(prefix + "_mask.bin")
        self.tokens = np.memmap(prefix + ".bin", dtype=np.uint16, mode="r")
        self.mask = np.memmap(prefix + "_mask.bin", dtype=np.uint8, mode="r")
        self.in_ram = False

    def load_to_ram(self):
        if not self.in_ram:
            self.tokens = np.fromfile(self.prefix + ".bin", dtype=np.uint16)
            self.mask = np.fromfile(self.prefix + "_mask.bin", dtype=np.uint8)
            self.in_ram = True

    def cache_in_ram(self, budget_bytes, log):
        if budget_bytes <= 0 or self.size_bytes > budget_bytes:
            log(f"ram cache: {self.label} using persistent memmap")
            return 0
        self.load_to_ram()
        log(f"ram cache: {self.label} loaded into RAM ({self.size_bytes / 1024**2:.1f} MiB)")
        return self.size_bytes


class SFTData(_SFTBase):
    label = "sft"

    def __init__(self, prefix, seq_len):
        super().__init__(prefix, seq_len)
        self.n = len(self.tokens)
        starts = np.load(prefix + "_idx.npy")
        self.starts = starts[starts + seq_len + 1 <= self.n]
        if len(self.starts) == 0:
            raise ValueError(f"{prefix} has no complete {seq_len}-token windows ({self.n} tokens total)")
        self.content = max(len(self.starts) * seq_len, self.n - (seq_len + 1))

    def __len__(self):
        return self.content

    def batch_into(self, size, rng, x_out, y_out):
        starts = rng.choice(self.starts, size)
        tokens, mask, L = self.tokens, self.mask, self.seq_len
        for i, s in enumerate(starts):
            s = int(s)
            x_out[i] = tokens[s:s + L]
            y_row = y_out[i]
            y_row[:] = tokens[s + 1:s + L + 1]
            y_row[mask[s + 1:s + L + 1] == 0] = -100


class VarLenSFTData(_SFTBase):
    label = "varlen sft"

    def __init__(self, prefix, seq_len, seed=1337):
        super().__init__(prefix, seq_len)
        raw_idx = np.load(prefix + "_idx.npy")
        if len(raw_idx) > 0 and int(raw_idx[-1]) == len(self.tokens):
            self.offsets = raw_idx
        else:
            self.offsets = np.append(raw_idx, len(self.tokens))
        self.n = len(self.offsets) - 1
        self.total_tokens = len(self.tokens)
        if self.n <= 0 or not any(min(int(self.offsets[i + 1] - self.offsets[i]) - 1, self.seq_len) >= 8 for i in range(self.n)):
            raise ValueError(f"{prefix} has no valid sequences of length >= 8")
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.n)
        self.pos = 0

    def __len__(self):
        return self.total_tokens

    def slice_item(self, idx):
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        t = np.array(self.tokens[s:e], dtype=np.int64)
        m = np.array(self.mask[s:e], dtype=np.uint8)
        L = min(len(t) - 1, self.seq_len)
        if L < 8:
            return None
        x_np = t[:L]
        y_np = t[1:L + 1].copy()
        y_np[m[1:L + 1] == 0] = -100
        pad_L = min(((L + 15) // 16) * 16, self.seq_len)
        if pad_L > L:
            x_pad = np.full(pad_L, EOT, dtype=np.int64)
            y_pad = np.full(pad_L, -100, dtype=np.int64)
            x_pad[:L] = x_np
            y_pad[:L] = y_np
            x_np, y_np = x_pad, y_pad
        return torch.from_numpy(x_np).unsqueeze(0), torch.from_numpy(y_np).unsqueeze(0), L

    def next_item(self):
        while True:
            if self.pos >= self.n:
                self.order = self.rng.permutation(self.n)
                self.pos = 0
            idx = int(self.order[self.pos])
            self.pos += 1
            item = self.slice_item(idx)
            if item is not None:
                return item


class CompactAdamW:
    def __init__(self, model, lr=7e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.masters = [p.detach().float().clone() for p in self.params]
        self.m = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self.wd = [weight_decay if p.dim() >= 2 else 0.0 for p in self.params]
        self.param_groups = [{"lr": lr}]
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0

    @torch.no_grad()
    def step(self):
        lr = self.param_groups[0]["lr"]
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        for p, w, m, v, wd in zip(self.params, self.masters, self.m, self.v, self.wd):
            if p.grad is None:
                continue
            g = p.grad.float()
            if wd != 0.0:
                w.mul_(1.0 - lr * wd)
            mf = m.float().mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            vf = v.float().mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            m.copy_(mf.to(torch.bfloat16))
            v.copy_(vf.to(torch.bfloat16))
            denom = vf.sqrt_().mul_(inv_sqrt_bc2).add_(self.eps)
            w.addcdiv_(mf, denom, value=-step_size)
            p.copy_(w.to(p.dtype))

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def state_dict(self):
        return {"t": self.t, "masters": self.masters, "m": self.m, "v": self.v}

    def load_state_dict(self, state):
        self.t = int(state["t"])
        for dst, src in zip(self.masters, state["masters"]):
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.m, state["m"]):
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        for dst, src in zip(self.v, state["v"]):
            dst.copy_(src.to(dst.device, dtype=dst.dtype))


class BatchPrefetcher:
    def __init__(self, data, batch_size, seq_len, rng, device, queue_size=64, overlap=False):
        self.data = data
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = rng
        self.device = device
        self.use_cuda = device.type == "cuda"
        self.queue_size = queue_size
        n_slots = max(1, queue_size)
        self.buffers = [torch.empty((2, batch_size, seq_len), dtype=torch.int64, pin_memory=self.use_cuda) for _ in range(n_slots)]
        self.x_np = [t[0].numpy() for t in self.buffers]
        self.y_np = [t[1].numpy() for t in self.buffers]
        self.consumed_state = rng.bit_generator.state
        self.timer = None
        self.stream = torch.cuda.Stream(device=device) if overlap and self.use_cuda else None
        self.pending = None
        self.events = [torch.cuda.Event() if self.use_cuda else None for _ in range(n_slots)]
        self.error = None
        self.thread = None
        if queue_size > 0:
            self.stop = threading.Event()
            self.free_q = queue.Queue(maxsize=n_slots)
            self.ready_q = queue.Queue(maxsize=n_slots)
            for idx in range(n_slots):
                self.free_q.put((idx, None))
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()

    def _worker(self):
        try:
            while not self.stop.is_set():
                item = self.free_q.get()
                if item is None:
                    break
                idx, ev = item
                if self.stop.is_set():
                    break
                if ev is not None:
                    ev.synchronize()
                self.data.batch_into(self.batch_size, self.rng, self.x_np[idx], self.y_np[idx])
                self.ready_q.put((idx, self.rng.bit_generator.state))
        except Exception as e:
            self.error = e
            self.ready_q.put(None)

    def next(self):
        if self.stream is None:
            batch, self.consumed_state = self._fetch()
            return batch.unbind()
        current = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            if self.pending is None:
                self.pending = self._fetch()
            batch, self.consumed_state = self.pending
            current.wait_stream(self.stream)
            batch.record_stream(current)
            self.pending = self._fetch()
        return batch.unbind()

    def _fetch(self):
        if self.thread is None:
            if self.use_cuda and self.events[0] is not None:
                self.events[0].synchronize()
            self.data.batch_into(self.batch_size, self.rng, self.x_np[0], self.y_np[0])
            state = self.rng.bit_generator.state
            batch = self.transfer(0)
            if self.use_cuda:
                self.events[0].record()
            return batch, state
        item = self.ready_q.get()
        if item is None:
            raise self.error
        idx, state = item
        batch = self.transfer(idx)
        ev = self.events[idx]
        if ev is not None:
            ev.record()
        self.free_q.put((idx, ev))
        return batch, state

    def transfer(self, idx):
        scope = self.timer.scope("transfer") if self.timer else contextlib.nullcontext()
        with scope:
            return self.buffers[idx].to(self.device, non_blocking=self.use_cuda, copy=True)

    def close(self):
        if self.stream is not None:
            self.stream.synchronize()
            self.pending = None
        if self.thread is None:
            return
        self.stop.set()
        while True:
            try:
                self.ready_q.get_nowait()
            except queue.Empty:
                break
        try:
            self.free_q.put_nowait(None)
        except queue.Full:
            try:
                self.free_q.get_nowait()
            except queue.Empty:
                pass
            self.free_q.put_nowait(None)
        self.thread.join()
        self.thread = None


def _snapshot_cpu(obj, memo=None):
    if memo is None:
        memo = {}
    if isinstance(obj, torch.Tensor):
        key = (obj.data_ptr(), obj.shape, obj.stride(), obj.dtype)
        if key not in memo:
            memo[key] = obj.detach().to("cpu", copy=True)
        return memo[key]
    if isinstance(obj, dict):
        return {k: _snapshot_cpu(v, memo) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_snapshot_cpu(v, memo) for v in obj]
    return obj


def _build_payload(model, optimizer, step, total_steps, args, best_val=None, snapshot=False):
    model_state = model.state_dict()
    opt_state = optimizer.state_dict() if optimizer is not None else None
    if snapshot:
        model_state = _snapshot_cpu(model_state)
        opt_state = _snapshot_cpu(opt_state) if opt_state is not None else None
    return {
        "model": model_state,
        "optimizer": opt_state,
        "optimizer_name": getattr(args, "optimizer", "adamw"),
        "training": getattr(args, "training_state", None),
        "config": model.cfg.to_dict(),
        "model_name": args.model_name,
        "step": step,
        "total_steps": total_steps,
        "stage": args.stage,
        "compact_adam": bool(args.compact_adam),
        "best_val": best_val,
    }


def write_checkpoint(path, payload, keep=1):
    tmp = path + ".tmp"
    try:
        torch.save(payload, tmp)
        if keep > 1 and os.path.basename(path) == "ckpt.pt":
            for i in range(keep - 1, 0, -1):
                old = path if i == 1 else f"{path}.{i - 1}"
                if os.path.exists(old):
                    os.link(old, tmp + ".prev")
                    os.replace(tmp + ".prev", f"{path}.{i}")
        os.replace(tmp, path)
        if os.path.basename(path) == "ckpt.pt":
            directory = os.path.dirname(path) or "."
            for old in os.listdir(directory):
                if old.startswith("ckpt.pt.") and old[8:].isdigit() and int(old[8:]) >= keep:
                    os.unlink(os.path.join(directory, old))
    finally:
        for pending in (tmp, tmp + ".prev"):
            if os.path.exists(pending):
                os.unlink(pending)


def snapshot_path(args, step, total_steps):
    if step == total_steps or step in args.snapshot_steps or (
        args.snapshot_every and step % args.snapshot_every == 0
    ):
        return os.path.join(args.out_dir, "snapshots", f"step_{step:08d}.pt")
    return None


def publish_snapshot(path, payload, source=None):
    """Publish a complete file without replacing an earlier snapshot."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    if os.path.lexists(path):
        return
    unsupported = (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK, errno.ENOSYS)
    if source is not None:
        try:
            os.link(source, path)
            return
        except FileExistsError:
            return
        except OSError as exc:
            if exc.errno not in unsupported:
                raise
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".snapshot-", delete=False) as tmp:
        try:
            if source is None:
                torch.save(payload, tmp)
            else:
                with open(source, "rb") as src:
                    shutil.copyfileobj(src, tmp)
            tmp.close()
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                return
            except OSError as exc:
                if exc.errno not in unsupported:
                    raise
                # Filesystems without hard links use the trainer's single-writer guarantee.
                if not os.path.lexists(path):
                    os.replace(tmp.name, path)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


def write_outputs(path, payload, keep, archive, weights_only):
    if path is not None:
        write_checkpoint(path, payload, keep)
    if archive is not None:
        if weights_only:
            keys = ("model", "config", "model_name", "stage", "step")
            publish_snapshot(archive, {key: payload[key] for key in keys})
        else:
            publish_snapshot(archive, payload, source=path)


def save(path, model, optimizer, step, total_steps, args, best_val=None):
    payload = _build_payload(model, optimizer, step, total_steps, args, best_val=best_val)
    write_checkpoint(path, payload, getattr(args, "keep_checkpoints", 1))


class AsyncSaver:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.thread = None
        self.error = None

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            err, self.error = self.error, None
            raise err

    def save_async(self, path, model, optimizer, step, total_steps, args, best_val=None, on_done=None,
                   *, archive=None):
        self.wait()
        if path is None and archive is None:
            return
        weights_only = getattr(args, "snapshot_weights_only", False)
        if path is None and weights_only:
            optimizer = None
        payload = _build_payload(model, optimizer, step, total_steps, args, best_val=best_val,
                                 snapshot=self.enabled)

        def write():
            write_outputs(path, payload, getattr(args, "keep_checkpoints", 1), archive, weights_only)
            if on_done is not None:
                on_done()

        if not self.enabled:
            write()
            return

        def _write():
            try:
                write()
            except Exception as e:
                self.error = e

        self.thread = threading.Thread(target=_write, daemon=False)
        self.thread.start()

    def save_sync(self, path, model, optimizer, step, total_steps, args, best_val=None, *, archive=None):
        self.wait()
        payload = _build_payload(model, optimizer, step, total_steps, args, best_val=best_val)
        write_outputs(path, payload, getattr(args, "keep_checkpoints", 1), archive,
                      getattr(args, "snapshot_weights_only", False))


def load_pretrain_data(data_dir, mix, seq_len, log):
    parts, vals = [], {}
    for item in mix.split(","):
        item = item.strip()
        if not item:
            continue
        name, epochs = item.split("=")
        path = os.path.join(data_dir, f"pt_{name}_train.bin")
        if float(epochs) <= 0:
            continue
        if not os.path.exists(path):
            log(f"warning: {path} not found, source '{name}' skipped")
            continue
        parts.append((name, PretrainData(path, seq_len), float(epochs)))
        val_path = os.path.join(data_dir, f"pt_{name}_val.bin")
        if os.path.exists(val_path) and os.path.getsize(val_path) // 2 > seq_len + 1:
            vals[name] = PretrainData(val_path, seq_len)
        else:
            log(f"warning: {val_path} missing or too short for seq_len={seq_len}, val eval skipped for '{name}'")
    if not parts:
        raise SystemExit(f"no pretrain data in {data_dir}, run scripts/prepare_data.py first")
    return MixtureData(parts), vals


def load_stage_data(args, cfg, start_step, rank, log):
    if args.stage == "pretrain":
        return load_pretrain_data(args.data_dir, args.mix, cfg.max_seq_len, log)
    sft_tr = os.path.join(args.data_dir, "sft_train")
    sft_va = os.path.join(args.data_dir, "sft_val")
    if not os.path.exists(sft_tr + ".bin"):
        raise SystemExit(f"no SFT data in {args.data_dir}, run the data preparation script first")
    meta_path = os.path.join(args.data_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            data_seq = json.load(f).get("seq_len")
        if data_seq and int(data_seq) > cfg.max_seq_len:
            msg = (
                f"data seq_len={data_seq} exceeds model max_seq_len={cfg.max_seq_len}; "
                f"run --stage context_8k first or pass --seq-len {data_seq} --rope-theta 500000"
            )
            if args.stage == "wiki_sft":
                raise SystemExit(msg)
            log(f"warning: {msg}")
    if args.varlen:
        train_data = VarLenSFTData(sft_tr, cfg.max_seq_len, seed=args.seed + start_step * 1000 + rank)
        val_data = {"sft": VarLenSFTData(sft_va, cfg.max_seq_len, seed=args.seed + 1)} if os.path.exists(sft_va + ".bin") else {}
        return train_data, val_data
    train_data = SFTData(sft_tr, cfg.max_seq_len)
    val_data = {"sft": SFTData(sft_va, cfg.max_seq_len)} if os.path.exists(sft_va + ".bin") else {}
    return train_data, val_data


def lr_at(step, total, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = min(1.0, (step - args.warmup) / max(1, total - args.warmup))
    min_lr = args.lr * args.min_lr_ratio
    return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))


def capture_state(args, tokens, prefetcher, data, device):
    state = {
        "tokens": tokens, "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "schedule": args.seq_schedule, "budget": args.token_budget,
        "lr": args.lr, "min_lr_ratio": args.min_lr_ratio, "warmup": args.warmup,
        "muon_lr": args.muon_lr,
    }
    if prefetcher is not None:
        state["sampler"] = prefetcher.consumed_state
    else:
        state.update(sampler=data.rng.bit_generator.state, order=data.order.tolist(), pos=data.pos)
    return state


def restore_state(state, data, rng, device):
    torch.set_rng_state(state["rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    if "order" in state:
        data.order = np.asarray(state["order"], dtype=np.int64)
        data.pos = state["pos"]
        rng = data.rng
    rng.bit_generator.state = state["sampler"]


@torch.no_grad()
def evaluate_varlen(model, data, n_eval, device):
    model.eval()
    use_cuda = device.type == "cuda"
    loss_sum = 0.0
    sup_total = 0
    k = min(data.n, max(1, n_eval))
    for idx in np.linspace(0, data.n - 1, k, dtype=np.int64):
        item = data.slice_item(int(idx))
        if item is None:
            continue
        x, y, _ = item
        x = x.to(device, non_blocking=use_cuda)
        y = y.to(device, non_blocking=use_cuda)
        nv = int((item[1] != -100).sum())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
            ls, nv = model.forward_loss_sum(x, y, valid=nv)
        loss_sum += ls
        sup_total += nv
    model.train()
    return float(loss_sum) / max(1, sup_total)


@torch.no_grad()
def evaluate(model, data, args, device, rng, eval_bufs=None):
    model.eval()
    use_cuda = device.type == "cuda"
    if eval_bufs is None:
        x_pin = torch.empty((args.micro_batch, data.seq_len), dtype=torch.int64, pin_memory=use_cuda)
        y_pin = torch.empty((args.micro_batch, data.seq_len), dtype=torch.int64, pin_memory=use_cuda)
        eval_bufs = (x_pin, y_pin, x_pin.numpy(), y_pin.numpy())
    x_pin, y_pin, x_np, y_np = eval_bufs
    ev = torch.cuda.Event() if use_cuda else None
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    for i in range(args.eval_batches):
        if i > 0 and ev is not None:
            ev.synchronize()
        data.batch_into(args.micro_batch, rng, x_np, y_np)
        x = x_pin.to(device, non_blocking=use_cuda)
        y = y_pin.to(device, non_blocking=use_cuda)
        if ev is not None:
            ev.record()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
            loss_sum += model(x, y).float()
    model.train()
    return (loss_sum / args.eval_batches).item()


def init_distributed():
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group(backend="nccl", device_id=device)
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend="gloo")
    else:
        rank = local_rank = 0
        world_size = local_world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return ddp, rank, local_rank, world_size, local_world_size, rank == 0, device


def train_step_varlen(model, train_data, args, device, world_size, ddp):
    use_cuda = device.type == "cuda"
    step_toks = 0
    step_sup = 0
    step_ls = 0.0
    scale_ref = 2048.0
    target_toks = max(1, args.batch_tokens // world_size)
    while step_toks < target_toks:
        x, y, real_L = train_data.next_item()
        nv = int((y != -100).sum())
        if nv == 0:
            step_toks += real_L
            continue
        x = x.to(device, non_blocking=use_cuda)
        y = y.to(device, non_blocking=use_cuda)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
            ls, nv = model.forward_loss_sum(x, y, head_chunk=min(512, model.head_chunk or 512), valid=nv)
        (ls / scale_ref).backward()
        step_ls += ls.detach()
        step_sup += nv
        step_toks += real_L
    if ddp:
        stats_t = torch.tensor([0, step_sup, step_toks], device=device, dtype=torch.float64)
        stats_t[0] = step_ls
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
        global_ls, global_sup, global_toks = stats_t.tolist()
        global_toks = int(global_toks)
        for p in model.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    else:
        global_ls, global_sup, global_toks = float(step_ls), float(step_sup), step_toks
    if global_sup > 0.0:
        corr = scale_ref / global_sup
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(corr)
    return global_ls / max(1.0, global_sup), global_toks


def train_step_packed(run_model, ddp_model, prefetcher, args, device, timer=None):
    use_cuda = device.type == "cuda"
    scope = timer.scope if timer is not None else lambda name: contextlib.nullcontext()
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    for micro_idx in range(args.grad_accum):
        with scope("batch"):
            x, y = prefetcher.next()
        sync_ctx = ddp_model.no_sync() if ddp_model is not None and micro_idx < args.grad_accum - 1 else contextlib.nullcontext()
        with sync_ctx:
            with scope("forward"), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                loss = run_model(x, y) / args.grad_accum
            with scope("backward"):
                loss.backward()
        with scope("accumulate"):
            loss_sum += loss.detach()
    return loss_sum


def packed_step_with_fallback(model, run_model, ddp_model, prefetcher, args, device, log):
    eager = run_model is model and model.liger is None and model.fused_ce is None
    if device.type != "cuda" or (eager and args.attention == "auto" and args.loss_backend == "chunked"):
        return train_step_packed(run_model, ddp_model, prefetcher, args, device), run_model
    # Keep the same samples if lazy compilation or an optional kernel fails during backward.
    batches = [prefetcher.next() for _ in range(args.grad_accum)]
    rng = torch.cuda.get_rng_state(device) if model.cfg.dropout else None
    try:
        with attention_backend(args.attention):
            return train_step_packed(run_model, ddp_model, BatchReplay(batches), args, device), run_model
    except Exception as exc:
        if ddp_model is not None:
            raise
        log(f"Retrying the same step with eager PyTorch: {type(exc).__name__}: {exc}")
        oom = isinstance(exc, torch.cuda.OutOfMemoryError)
    model.zero_grad(set_to_none=True)
    run_model = model
    args.no_compile = True
    args.attention = "auto"
    args.fused_blocks = args.repeat_kv = False
    args.loss_backend = "chunked"
    configure(model, args, device)
    if oom:
        model.grad_checkpoint = True
        model.head_chunk = min(512, model.head_chunk)
    if rng is not None:
        torch.cuda.set_rng_state(rng, device)
    torch.cuda.empty_cache()
    return train_step_packed(model, None, BatchReplay(batches), args, device), model


class BatchReplay:
    def __init__(self, batches):
        self.next = iter(batches).__next__


def build_model_and_optimizer(cfg, args, device, resume, init):
    if args.compact_adam and args.optimizer == "muon":
        raise ValueError("Muon requires FP32 weights and --no-compact-adam")
    if args.compact_adam and device.type == "cuda":
        model = PRoXAI(cfg).to(device=device, dtype=torch.bfloat16)
        cos, sin = rope_tables(cfg.max_seq_len, cfg.dim // cfg.n_heads, cfg.rope_theta)
        model.rope_cos = cos.to(device)
        model.rope_sin = sin.to(device)
    else:
        model = PRoXAI(cfg).to(device=device)
    model.grad_checkpoint = args.grad_checkpoint
    configure(model, args, device)
    if resume is not None:
        model.load_state_dict(resume["model"])
    elif init is not None:
        model.load_state_dict(init["model"])
    if args.compact_adam:
        optimizer = CompactAdamW(model, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    elif args.optimizer == "muon":
        optimizer = MuonAdamW(model, args, device.type)
    else:
        optimizer = model.configure_optimizer(args.lr, args.weight_decay, (0.9, 0.95), device.type)
    if resume is not None and resume.get("optimizer_name", "adamw") == args.optimizer:
        optimizer.load_state_dict(resume["optimizer"])
    elif resume is not None:
        print("Optimizer changed: keeping weights and schedule, initializing fresh optimizer states")
    return model, optimizer


def main():
    args = get_args()
    ddp, rank, local_rank, world_size, local_world_size, is_master, device = init_distributed()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    best_path = os.path.join(args.out_dir, "best.pt")
    final_path = os.path.join(args.out_dir, "final.pt")
    keep_best = args.stage in ("context_8k", "wiki_sft")

    resume = None if args.restart or not os.path.exists(ckpt_path) else torch.load(ckpt_path, map_location="cpu", mmap=True)
    init = None
    pretrain_init_warn = None
    if resume is not None:
        cfg = Config(**resume["config"])
    elif args.stage != "pretrain":
        if not os.path.exists(args.init):
            raise SystemExit(f"{args.init} not found, run the previous stage first")
        init = torch.load(args.init, map_location="cpu", mmap=True)
        cfg = Config(**init["config"])
    else:
        if args.init is not None:
            pretrain_init_warn = f"warning: --init ({args.init}) is ignored during pretrain"
        cfg = Config(vocab_size=load_tokenizer().get_vocab_size(), **PRESETS[args.model])

    if resume is None:
        if args.seq_len is not None:
            cfg.max_seq_len = args.seq_len
        if args.rope_theta is not None:
            cfg.rope_theta = args.rope_theta

    vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0
    args.varlen = False if args.stage == "pretrain" else (detect_varlen_sft(args.data_dir) if args.varlen is None else args.varlen)
    state = resume.get("training") if resume is not None else None
    if state:
        if args.seq_schedule and args.seq_schedule != state["schedule"]:
            raise ValueError("sequence schedule differs from checkpoint")
        args.seq_schedule = state["schedule"]
        if resume.get("optimizer_name", "adamw") == args.optimizer:
            for key in ("lr", "warmup", "min_lr_ratio", "muon_lr"):
                setattr(args, key, state[key])
    schedule = SequenceSchedule(args.seq_schedule, world_size) if args.seq_schedule else None
    if schedule:
        if args.stage != "pretrain" or (resume is not None and not state):
            raise ValueError("sequence schedule requires fresh pretraining or a scheduled checkpoint")
        cfg.max_seq_len = max(stage[1] for stage in schedule.stages)
    if args.optimizer == "muon" and args.compact_adam is None:
        args.compact_adam = False
    if args.varlen and args.loss_backend in ("liger", "cce"):
        print("Variable-length SFT: using chunked CE for dynamic masks")
        args.loss_backend = "chunked"
    if resume is not None and "compact_adam" in resume and args.optimizer != "muon":
        args.compact_adam = bool(resume["compact_adam"])
    elif args.compact_adam is None:
        args.compact_adam = False
    if args.grad_checkpoint is None:
        args.grad_checkpoint = cfg.dim >= 1024
    if args.micro_batch is None:
        if cfg.dim <= 768:
            args.micro_batch = 2 if (device.type == "cuda" and vram_gib <= 9.0) else 4
        else:
            args.micro_batch = 1 if cfg.max_seq_len >= 2048 else 2
    if args.grad_accum is None:
        args.grad_accum = max(1, args.batch_tokens // (args.micro_batch * world_size * cfg.max_seq_len))

    start_step = int(resume["step"]) if resume is not None else 0
    pending_logs = [pretrain_init_warn] if pretrain_init_warn else []
    train_data, val_data = load_stage_data(args, cfg, start_step, rank, pending_logs.append)

    if is_master:
        os.makedirs(args.out_dir, exist_ok=True)
        if resume is None and os.path.exists(best_path):
            os.remove(best_path)
    best_val = float(resume["best_val"]) if (resume is not None and resume.get("best_val") is not None) else float("inf")
    if is_master and resume is not None and keep_best and os.path.exists(best_path):
        best_ckpt = torch.load(best_path, map_location="cpu", mmap=True)
        if best_ckpt.get("best_val") is not None:
            best_val = min(best_val, float(best_ckpt["best_val"]))
        del best_ckpt

    log_file = open(os.path.join(args.out_dir, "log.txt"), "a") if is_master else None
    log_lock = threading.Lock()

    def log(msg):
        if not is_master:
            return
        with log_lock:
            log_file.write(msg + "\n")
            log_file.flush()
            print(msg, flush=True)

    prefetcher = None
    model = None
    optimizer = None
    step = start_step
    total_steps = 0
    updating = True
    saver = AsyncSaver(enabled=not args.sync_save)
    try:
        for msg in pending_logs:
            log(msg)
        model, optimizer = build_model_and_optimizer(cfg, args, device, resume, init)
        tokens_per_step = args.batch_tokens if args.varlen else args.micro_batch * args.grad_accum * world_size * cfg.max_seq_len
        tokens = state["tokens"] if state else start_step * tokens_per_step
        length = cfg.max_seq_len
        if schedule:
            length = schedule.apply(args, train_data, tokens)
            tokens_per_step = schedule.size(schedule.at(tokens))
            for source in val_data.values():
                source.seq_len = length
        args.token_budget = state["budget"] if state else None
        if resume is not None:
            total_steps = int(resume["total_steps"])
            del resume
        else:
            planned = args.tokens or len(train_data) * args.epochs
            total_steps = args.steps if args.steps > 0 else max(1, math.ceil(planned / tokens_per_step))
            if schedule:
                if args.steps:
                    raise ValueError("--seq-schedule uses a token budget, omit --steps")
                args.token_budget = math.ceil(planned)
                total_steps = schedule.steps(args.token_budget)
        del init

        ddp_model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None) if (ddp and not args.varlen) else None
        train_model = ddp_model if ddp_model is not None else model
        run_model = compile_model(train_model, args, device)
        rng = np.random.default_rng(args.seed + start_step * 1000 + rank if world_size > 1 else args.seed + start_step)
        if state and not ddp:
            restore_state(state, train_data, rng, device)

        mb_desc = f"varlen(~{args.batch_tokens})" if args.varlen else (f"{args.micro_batch}x{args.grad_accum}" + (f"x{world_size}" if world_size > 1 else ""))
        log(f"stage={args.stage} params={model.num_params() / 1e6:.1f}M seq={length} theta={cfg.rope_theta:g} "
            f"grad_ckpt={args.grad_checkpoint} compact_adam={args.compact_adam} data={args.data_dir} "
            f"micro_batch={mb_desc} tokens/step={tokens_per_step:,} "
            f"steps={start_step}->{total_steps} planned_tokens={(args.token_budget or total_steps * tokens_per_step) / 1e9:.2f}B lr={args.lr}")
        log(f"optimizer={args.optimizer} loss={args.loss_backend} attention={args.attention} "
            f"compile={args.compile_mode if run_model is not train_model else 'eager'}")
        if args.stage == "pretrain":
            log(f"mix: {train_data.describe()}")
        if start_step and not state:
            log("Legacy checkpoint: sampler state unavailable, using the original step-based seed")
        if start_step >= total_steps:
            log("nothing to do: training already finished (use --restart to train again)")
            return

        if args.ram_cache_gb is None:
            ckpt_headroom = model.num_params() * 14 if not args.sync_save else 0
            headroom = max(int(4.0 * 1024**3), int(2.5 * 1024**3) + ckpt_headroom)
            budget_bytes = max(0, available_ram_bytes() - headroom) // local_world_size
        else:
            budget_bytes = int(max(0.0, args.ram_cache_gb) * 1024**3) // local_world_size
        if is_master:
            val_bytes = sum(d.size_bytes for d in val_data.values())
            if budget_bytes >= val_bytes and val_bytes > 0:
                for d in val_data.values():
                    d.load_to_ram()
                budget_bytes -= val_bytes
        train_data.cache_in_ram(budget_bytes, log)

        use_cuda = device.type == "cuda"
        prefetcher = None if args.varlen else BatchPrefetcher(
            train_data, args.micro_batch, length, rng, device, args.prefetch, args.overlap
        )
        eval_bufs = None
        if is_master and not args.varlen and not schedule:
            eval_x = torch.empty((args.micro_batch, cfg.max_seq_len), dtype=torch.int64, pin_memory=use_cuda)
            eval_y = torch.empty((args.micro_batch, cfg.max_seq_len), dtype=torch.int64, pin_memory=use_cuda)
            eval_bufs = (eval_x, eval_y, eval_x.numpy(), eval_y.numpy())

        step = start_step
        t_last = time.time()
        tokens_since = 0
        speed = None
        avg_step_tokens = float(tokens_per_step)
        while step < total_steps:
            if schedule and tokens == schedule.at(tokens)[0] and step > start_step:
                prefetcher.close()
                rng.bit_generator.state = prefetcher.consumed_state
                length = schedule.apply(args, train_data, tokens)
                tokens_per_step = schedule.size(schedule.at(tokens))
                for source in val_data.values():
                    source.seq_len = length
                prefetcher = BatchPrefetcher(train_data, args.micro_batch, length, rng, device, args.prefetch, args.overlap)
                log(f"tokens={tokens} seq={length} micro_batch={args.micro_batch}x{args.grad_accum}")
            lr = lr_at(step, total_steps, args)
            if schedule and step >= args.warmup:
                warmup_tokens = schedule.size(schedule.stages[0]) * args.warmup
                progress = (tokens - warmup_tokens) / max(1, args.token_budget - warmup_tokens)
                lr = args.lr * (args.min_lr_ratio + 0.5 * (1 - args.min_lr_ratio) * (1 + math.cos(math.pi * progress)))
            set_lr(optimizer, args, lr)
            updating = True
            if args.varlen:
                loss_val, step_tokens_actual = train_step_varlen(model, train_data, args, device, world_size, ddp)
                loss_tensor = None
            else:
                loss_tensor, run_model = packed_step_with_fallback(
                    model, run_model, ddp_model, prefetcher, args, device, log
                )
                loss_val = None
                step_tokens_actual = tokens_per_step
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens += step_tokens_actual
            updating = False
            tokens_since += step_tokens_actual
            avg_step_tokens = 0.9 * avg_step_tokens + 0.1 * step_tokens_actual

            if step % args.log_every == 0 or step == total_steps:
                if loss_tensor is not None:
                    if ddp:
                        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
                    loss_val = float(loss_tensor)
                if is_master:
                    dt = max(time.time() - t_last, 1e-9)
                    rate = tokens_since / dt
                    speed = rate if speed is None or step - start_step <= 2 * args.log_every else 0.9 * speed + 0.1 * rate
                    eta = (total_steps - step) * avg_step_tokens / speed
                    log(f"step {step}/{total_steps} loss {loss_val:.4f} lr {lr:.2e} norm {float(norm):.2f} "
                        f"{rate / 1e3:.1f}k tok/s eta {eta / 3600:.2f}h")
                    t_last = time.time()
                    tokens_since = 0

            if step % args.eval_every == 0 or step == total_steps:
                if ddp:
                    dist.barrier()
                if is_master and val_data:
                    if args.varlen:
                        vals = {k: evaluate_varlen(model, d, max(40, args.eval_batches * 4), device) for k, d in val_data.items()}
                    else:
                        vals = {k: evaluate(model, d, args, device, np.random.default_rng(0), eval_bufs) for k, d in val_data.items()}
                    val_loss = sum(vals.values()) / len(vals)
                    tag = ""
                    if keep_best and val_loss < best_val:
                        best_val = val_loss
                        saver.save_sync(best_path, model, None, step, total_steps, args, best_val=best_val)
                        tag = " *best*"
                    detail = " (" + ", ".join(f"{k} {v:.4f}" for k, v in vals.items()) + ")" if len(vals) > 1 else ""
                    log(f"step {step} val_loss {val_loss:.4f}{detail}{tag}")
                if ddp:
                    dist.barrier()
                t_last = time.time()
                tokens_since = 0

            if is_master and step < total_steps:
                rolling = step % args.save_every == 0
                archive = snapshot_path(args, step, total_steps)
                if archive and os.path.lexists(archive):
                    archive = None
                if rolling or archive:
                    saved_step = step
                    args.training_state = capture_state(args, tokens, prefetcher, train_data, device)
                    cur_best = best_val if math.isfinite(best_val) else None
                    saved_paths = ", ".join(p for p in (ckpt_path if rolling else None, archive) if p)
                    saver.save_async(
                        ckpt_path if rolling else None, model, optimizer, saved_step, total_steps, args,
                        best_val=cur_best, archive=archive,
                        on_done=lambda s=saved_step, paths=saved_paths: log(f"checkpoint saved (step {s}): {paths}"),
                    )
                    t_last = time.time()
                    tokens_since = 0

        if is_master:
            args.training_state = capture_state(args, tokens, prefetcher, train_data, device)
            cur_best = best_val if math.isfinite(best_val) else None
            archive = snapshot_path(args, step, total_steps)
            saver.save_sync(ckpt_path, model, optimizer, step, total_steps, args, best_val=cur_best,
                            archive=archive)
            log(f"final snapshot (step {step}): {archive}")
            if keep_best and os.path.exists(best_path):
                tmp_final = final_path + ".tmp"
                shutil.copy2(best_path, tmp_final)
                os.replace(tmp_final, final_path)
                log(f"done. final model (best val_loss {best_val:.4f}): {final_path}")
            else:
                saver.save_sync(final_path, model, None, step, total_steps, args, best_val=cur_best)
                log(f"done. final model: {final_path}")
        if ddp:
            dist.barrier()
    except KeyboardInterrupt:
        if is_master and model is not None and total_steps > 0 and not updating:
            args.training_state = capture_state(args, tokens, prefetcher, train_data, device)
            cur_best = best_val if math.isfinite(best_val) else None
            saver.save_sync(ckpt_path, model, optimizer, step, total_steps, args, best_val=cur_best)
            log(f"interrupted at step {step}, checkpoint saved: {ckpt_path}. Run the same command to resume.")
        elif is_master:
            log("Interrupted during an update. Resume from the last completed checkpoint.")
        sys.exit(130)
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if is_master:
            try:
                saver.wait()
            finally:
                if log_file is not None:
                    log_file.close()
        if ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
