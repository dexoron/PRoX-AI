"""Inference-only adapter for the supplied PRoXAI architecture."""
import hashlib
import random
import time

import torch
import torch.nn.functional as F

from model import apply_rope


class CachedBatch:
    """Left-padded prefill, per-row RoPE positions, preallocated KV storage."""

    def __init__(self, model, prompts, max_tokens):
        self.model = model
        self.device = model.tok_emb.weight.device
        ctx = model.cfg.max_seq_len
        if ctx < 2:
            raise ValueError("Invalid context length")
        if any(not p for p in prompts):
            raise ValueError("Empty token prompt")
        if any(len(p) >= ctx for p in prompts):
            raise ValueError("A prompt does not fit the checkpoint context")
        self.lengths = [len(p) for p in prompts]
        self.width = max(self.lengths)
        self.limits = [min(max_tokens, ctx - n) for n in self.lengths]
        self.capacity = self.width + max(self.limits)
        self.pads = torch.tensor([self.width - n for n in self.lengths], device=self.device)
        self.padded = len(set(self.lengths)) > 1
        self.idx = torch.tensor([[0] * (self.width-len(p)) + p for p in prompts],
                                device=self.device, dtype=torch.long)
        self.cache = [None] * len(model.layers)
        self.pos = 0

    def forward(self, idx):
        model = self.model
        B, T = idx.shape
        start = self.pos
        end = start + T
        if end > self.capacity:
            raise ValueError("KV cache overflow")
        global_positions = torch.arange(start, end, device=self.device)
        positions = (global_positions[None, :] - self.pads[:, None]).clamp(
            0, model.cfg.max_seq_len - 1
        )
        cos = model.rope_cos[positions][:, None, :, :]
        sin = model.rope_sin[positions][:, None, :, :]
        mask = None
        if self.padded:
            keys = torch.arange(end, device=self.device)
            valid = keys[None, None, :] >= self.pads[:, None, None]
            causal = keys[None, None, :] <= global_positions[None, :, None]
            # Pad queries attend to their own key, avoiding all-masked rows.
            pad_queries = global_positions[None, :] < self.pads[:, None]
            own = keys[None, None, :] == global_positions[None, :, None]
            mask = ((valid & causal) | (pad_queries[:, :, None] & own))[:, None, :, :]
        x = model.tok_emb(idx)
        for i, layer in enumerate(model.layers):
            a = layer.attn
            h = layer.attn_norm(x)
            q = a.wq(h).view(B, T, a.n_heads, a.head_dim).transpose(1, 2)
            k = a.wk(h).view(B, T, a.n_kv_heads, a.head_dim).transpose(1, 2)
            v = a.wv(h).view(B, T, a.n_kv_heads, a.head_dim).transpose(1, 2)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            if self.cache[i] is None:
                shape = (B, a.n_kv_heads, self.capacity, a.head_dim)
                self.cache[i] = (k.new_empty(shape), v.new_empty(shape))
            kc, vc = self.cache[i]
            kc[:, :, start:end].copy_(k)
            vc[:, :, start:end].copy_(v)
            k, v = kc[:, :, :end], vc[:, :, :end]
            if a.repeat_kv and a.enable_gqa:
                r = a.n_heads // a.n_kv_heads
                k, v = k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                is_causal=(mask is None and T > 1), dropout_p=0.0,
                enable_gqa=a.enable_gqa and not a.repeat_kv,
            )
            x = x + a.wo(y.transpose(1, 2).reshape(B, T, -1))
            x = x + layer.ffn(layer.ffn_norm(x))
        self.pos = end
        return model.lm_head(model.norm(x[:, -1, :]))


def task_rng(seed, task_id):
    return random.Random(int.from_bytes(hashlib.sha256(
        f"{seed}:{task_id}".encode()).digest()[:8], "little"))


@torch.inference_mode()
def generate_batch(model, prompts, task_ids, args, stop_early=None):
    """One GPU sync per decode iteration, no per-token model reload or KV copy."""
    started = time.monotonic()
    batch = CachedBatch(model, prompts, args.max_tokens)
    device = batch.device
    B = len(prompts)
    generated = [[] for _ in prompts]
    active = [True] * B
    args.stop_reasons = ["unknown"] * B
    stop_ids = getattr(args, "stop_ids", (0,))
    penalty = getattr(args, "repetition_penalty", 1.3)
    seen = torch.zeros((B, model.cfg.vocab_size), device=device, dtype=torch.bool)
    rngs = [task_rng(args.seed, name) for name in task_ids]
    uniforms = torch.tensor([[r.random() for r in rngs] for _ in range(max(batch.limits))],
                            device=device, dtype=torch.float32)
    rows = torch.arange(B, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = batch.forward(batch.idx)
        for i in range(max(batch.limits)):
            if time.monotonic() - started > args.generation_timeout:
                raise TimeoutError("Generation batch timed out; completed batches were retained")
            logits = logits.float()
            logits = torch.where(seen, torch.where(logits > 0, logits / penalty, logits * penalty), logits)
            if args.temperature == 0:
                ids = logits.argmax(dim=-1)
            else:
                # The stock sampler sorts the entire vocabulary; only the top 50
                # candidates can survive. Exact boundary ties can differ from stock.
                values, indices = torch.topk(logits / args.temperature,
                                             min(50, logits.shape[-1]), dim=-1)
                probs = values.softmax(dim=-1)
                cdf = probs.cumsum(dim=-1)
                probs = probs.masked_fill(cdf - probs > 0.9, 0)
                cdf = probs.cumsum(dim=-1)
                threshold = uniforms[i, :, None] * cdf[:, -1:]
                choice = (cdf <= threshold).sum(dim=-1).clamp(max=probs.shape[-1]-1)
                ids = indices.gather(1, choice[:, None]).squeeze(1)
            numbers = ids.tolist()
            for j, tid in enumerate(numbers):
                if not active[j]:
                    continue
                if tid in stop_ids:
                    args.stop_reasons[j] = f"eos:{tid}"
                    active[j] = False
                else:
                    generated[j].append(tid)
                    if len(generated[j]) >= batch.limits[j]:
                        args.stop_reasons[j] = "token_or_context_limit"
                        active[j] = False
                    elif stop_early and i % 8 == 7 and stop_early(j, generated[j]):
                        args.stop_reasons[j] = "callback"
                        active[j] = False
            if not any(active):
                break
            seen[rows, ids] = True
            logits = batch.forward(ids[:, None])
    if time.monotonic() - started > args.generation_timeout:
        raise TimeoutError("Generation batch timed out")
    return generated, time.monotonic() - started


@torch.inference_mode()
def generate_stock(model, prompts, task_ids, args, stop_early=None):
    """Compatibility path using the project's own model.stream (no reload)."""
    if len(prompts) != 1:
        raise ValueError("Stock engine requires batch size 1")
    if len(prompts[0]) >= model.cfg.max_seq_len:
        raise ValueError("A prompt does not fit the checkpoint context")
    device = model.tok_emb.weight.device
    rng = task_rng(args.seed, task_ids[0])
    seed = rng.randrange(2**63)
    started = time.monotonic()
    out = []
    args.stop_reasons = ["stream_end"]
    stop_ids = getattr(args, "stop_ids", (0,))
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for tid in model.stream(prompts[0], max_new_tokens=args.max_tokens,
                                    temperature=args.temperature, top_k=50, top_p=0.9,
                                    repetition_penalty=getattr(args, "repetition_penalty", 1.3), stop_ids=stop_ids):
                if tid in stop_ids:
                    args.stop_reasons[0] = f"eos:{tid}"
                    break
                out.append(tid)
                if time.monotonic() - started > args.generation_timeout:
                    raise TimeoutError("Generation timed out; completed batches were retained")
                if stop_early and len(out) % 8 == 0 and stop_early(0, out):
                    args.stop_reasons[0] = "callback"
                    break
    return [out], time.monotonic() - started


@torch.inference_mode()
def verify_engine(model, prompts):
    """Check mixed lengths, prefill and several decode steps against stock model."""
    prompts = [p[:min(len(p), model.cfg.max_seq_len - 5)] for p in prompts[:2]]
    if not prompts or not all(prompts):
        raise ValueError("Need a nonempty prompt and context >= 6")
    if len(prompts) == 1 or len(prompts[0]) == len(prompts[1]):
        p = prompts[0]
        prompts = [p, p[:-1] if len(p) > 1 else p + p]
    device = model.tok_emb.weight.device
    batch = CachedBatch(model, prompts, 4)
    refs = [[[None, None] for _ in model.layers] for _ in prompts]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i in range(4):
            if i == 0:
                actual = batch.forward(batch.idx)
                expected = [model(torch.tensor([p], device=device),
                                  cache=refs[j], start_pos=0) for j, p in enumerate(prompts)]
            else:
                idx = torch.tensor([[1+j] for j in range(len(prompts))], device=device)
                actual = batch.forward(idx)
                expected = [model(idx[j:j+1], cache=refs[j], start_pos=len(p)+i-1)
                            for j,p in enumerate(prompts)]
            expected = torch.cat(expected, dim=0).float()
            actual = actual.float()
            error = (actual-expected).abs().max().item()
            print(f"Engine parity {i}: max abs error={error:.6g}", flush=True)
            torch.testing.assert_close(actual, expected,
                                       atol=0.15 if device.type=="cuda" else 0.001,
                                       rtol=0.05 if device.type=="cuda" else 0.001)
