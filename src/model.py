import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    vocab_size: int = 32768
    dim: int = 768
    n_layers: int = 20
    n_heads: int = 12
    n_kv_heads: int = 4
    hidden_dim: int = 2048
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "fluorite": {},
    "quartz": {
        "dim": 1024,
        "n_layers": 24,
        "n_heads": 16,
        "n_kv_heads": 4,
        "hidden_dim": 2816,
        "max_seq_len": 2048,
        "rope_theta": 50000.0,
    },
    "calcite": {
        "dim": 256,
        "n_layers": 8,
        "n_heads": 4,
        "n_kv_heads": 2,
        "hidden_dim": 1024,
        "max_seq_len": 512,
        "rope_theta": 10000.0,
    },
    "ferrum": {
        "dim": 512,
        "n_layers": 16,
        "n_heads": 8,
        "n_kv_heads": 4,
        "hidden_dim": 1536,
        "max_seq_len": 4096,
        "rope_theta": 50000.0,
    },
}


def rope_tables(seq_len, head_dim, theta):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(seq_len).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class RMSNorm(nn.Module):
    liger = None

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        if self.liger is not None and x.is_cuda:
            return self.liger.LigerRMSNormFunction.apply(
                x, self.weight, self.eps, 0.0, "llama", False, None
            )
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class Attention(nn.Module):
    liger = None
    repeat_kv = False

    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout
        self.enable_gqa = self.n_heads != self.n_kv_heads

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.liger is not None and q.is_cuda:
            q, k = self.liger.LigerRopeFunction.apply(q, k, cos[None], sin[None])
        else:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        has_cache = cache is not None and cache[0] is not None
        if has_cache and T > 1:
            raise ValueError(
                "multi-token prefill with a non-empty KV cache is not supported"
            )
        if cache is not None:
            if has_cache:
                k = torch.cat([cache[0], k], dim=2)
                v = torch.cat([cache[1], v], dim=2)
            cache[0], cache[1] = k, v
        if self.repeat_kv and self.enable_gqa:
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=T > 1,
            dropout_p=self.dropout if self.training else 0.0,
            enable_gqa=self.enable_gqa and not self.repeat_kv,
        )
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class FeedForward(nn.Module):
    liger = None

    def __init__(self, cfg):
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)

    def forward(self, x):
        if self.liger is not None and x.is_cuda:
            return self.w2(self.liger.LigerSiLUMulFunction.apply(self.w1(x), self.w3(x)))
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn = FeedForward(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache)
        return x + self.ffn(self.ffn_norm(x))


class PRoXAI(nn.Module):
    profile_timer = None

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = False
        self.head_chunk = 1024
        self.pretrain = False
        self.fused_ce = None
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        cos, sin = rope_tables(cfg.max_seq_len, cfg.dim // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _encode_hidden(self, idx, targets=None, cache=None, start_pos=0):
        T = idx.size(1)
        x = self.tok_emb(idx)
        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]
        for i, layer in enumerate(self.layers):
            if self.grad_checkpoint and self.training and targets is not None:
                x = checkpoint(layer, x, cos, sin, None, use_reentrant=False)
            else:
                x = layer(x, cos, sin, None if cache is None else cache[i])
        return self.norm(x)

    def _chunk_ce(self, xc, tc):
        logits = self.lm_head(xc)
        if self.profile_timer is not None:
            with self.profile_timer.scope("cross_entropy"):
                return F.cross_entropy(logits.float(), tc, ignore_index=-100, reduction="sum")
        return F.cross_entropy(logits.float(), tc, ignore_index=-100, reduction="sum")

    def _loss_sum_chunked(self, x_flat, t_flat, chunk_size):
        if self.fused_ce is not None and x_flat.is_cuda:
            if self.profile_timer is not None:
                with self.profile_timer.scope("fused_projection_ce"):
                    return self.fused_ce(self.lm_head.weight, x_flat, t_flat)
            return self.fused_ce(self.lm_head.weight, x_flat, t_flat)
        if not chunk_size or x_flat.size(0) <= chunk_size:
            return self._chunk_ce(x_flat, t_flat)
        loss_sum = x_flat.new_zeros((), dtype=torch.float32)
        for s in range(0, x_flat.size(0), chunk_size):
            xc = x_flat[s : s + chunk_size]
            tc = t_flat[s : s + chunk_size]
            if self.grad_checkpoint and self.training:
                loss_sum = loss_sum + checkpoint(
                    self._chunk_ce, xc, tc, use_reentrant=False
                )
            else:
                loss_sum = loss_sum + self._chunk_ce(xc, tc)
        return loss_sum

    def forward_loss_sum(self, idx, targets, head_chunk=512, valid=None):
        x = self._encode_hidden(idx, targets=targets)
        x_flat = x.reshape(-1, x.size(-1))
        t_flat = targets.reshape(-1)
        if valid is None:
            valid = int((t_flat != -100).sum().item())
        return self._loss_sum_chunked(x_flat, t_flat, head_chunk), valid

    def forward(self, idx, targets=None, cache=None, start_pos=0):
        x = self._encode_hidden(idx, targets=targets, cache=cache, start_pos=start_pos)
        if targets is None:
            return self.lm_head(x[:, -1, :])
        x_flat = x.reshape(-1, x.size(-1))
        t_flat = targets.reshape(-1)
        loss_sum = self._loss_sum_chunked(x_flat, t_flat, self.head_chunk)
        if self.pretrain:
            return loss_sum / t_flat.numel()
        return loss_sum / (t_flat != -100).sum().clamp(min=1)

    def configure_optimizer(self, lr, weight_decay, betas, device_type):
        decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups, lr=lr, betas=betas, fused=device_type == "cuda"
        )

    @torch.no_grad()
    def stream(
        self,
        prompt_ids,
        max_new_tokens=256,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.1,
        stop_ids=(),
    ):
        device = self.tok_emb.weight.device
        prompt_ids = prompt_ids[-(self.cfg.max_seq_len - 1) :]
        room = self.cfg.max_seq_len - len(prompt_ids)
        cache = [[None, None] for _ in range(self.cfg.n_layers)]
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits = self(idx, cache=cache, start_pos=0)
        pos = len(prompt_ids)
        generated = []
        limit = min(max_new_tokens, room)
        for step_idx in range(limit):
            logits = logits.float()[0]
            if repetition_penalty != 1.0 and generated:
                seen = torch.tensor(sorted(set(generated)), device=device)
                vals = logits[seen]
                logits[seen] = torch.where(
                    vals > 0, vals / repetition_penalty, vals * repetition_penalty
                )
            if temperature <= 0:
                next_id = int(torch.argmax(logits))
            else:
                logits = logits / temperature
                if top_k:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[-1]
                    logits[logits < kth] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    sorted_probs[(cum - sorted_probs) > top_p] = 0.0
                    probs = torch.zeros_like(probs).scatter_(
                        0, sorted_idx, sorted_probs
                    )
                next_id = int(torch.multinomial(probs / probs.sum(), 1))
            if next_id in stop_ids:
                break
            generated.append(next_id)
            yield next_id
            if step_idx + 1 >= limit:
                break
            idx = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits = self(idx, cache=cache, start_pos=pos)
            pos += 1
