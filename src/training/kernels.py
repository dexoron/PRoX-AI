import contextlib
import warnings

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "math": SDPBackend.MATH,
}


def attention_backend(name):
    return sdpa_kernel(BACKENDS[name]) if name != "auto" else contextlib.nullcontext()


def exact_cce(weight, hidden, targets):
    from cut_cross_entropy import linear_cross_entropy
    # CCE's Triton kernels do not inherit autocast from nn.Linear.
    if torch.is_autocast_enabled("cuda"):
        hidden = hidden.to(torch.get_autocast_dtype("cuda"))
    return linear_cross_entropy(hidden, weight, targets, ignore_index=-100,
                                reduction="sum", filter_eps=None, impl="cce")


def configure(model, args, device):
    model.head_chunk = args.head_chunk
    model.pretrain = args.stage == "pretrain"
    model.fused_ce = None
    model.liger = None
    if args.loss_backend == "cce":
        try:
            if device.type != "cuda":
                raise ImportError("CUDA required")
            import cut_cross_entropy
            if not hasattr(cut_cross_entropy, "linear_cross_entropy"):
                raise ImportError("linear_cross_entropy missing")
            model.fused_ce = exact_cce
        except (ImportError, OSError, RuntimeError) as exc:
            warnings.warn(f"CCE unavailable ({exc}), using PyTorch")
            args.loss_backend = "chunked"
    if args.loss_backend == "liger" or args.fused_blocks:
        try:
            if device.type != "cuda":
                raise ImportError("CUDA required")
            from liger_kernel import ops
            if args.loss_backend == "liger":
                from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
                model.fused_ce = LigerFusedLinearCrossEntropyLoss(
                    reduction="sum", ignore_index=-100, accum_dtype=torch.float32
                )
            if args.fused_blocks:
                model.liger = ops
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            warnings.warn(f"Liger unavailable ({exc}), using PyTorch")
            if args.loss_backend == "liger":
                args.loss_backend = "chunked"
            args.fused_blocks = False
    for layer in model.layers:
        layer.attn.liger = layer.ffn.liger = model.liger
        layer.attn_norm.liger = layer.ffn_norm.liger = model.liger
        layer.attn.repeat_kv = args.repeat_kv
    model.norm.liger = model.liger
    if args.loss_backend == "full":
        model.head_chunk = 0


def compile_model(model, args, device):
    if args.no_compile or device.type != "cuda" or args.varlen:
        return model
    try:
        return torch.compile(model, mode=args.compile_mode, dynamic=False, fullgraph=args.fullgraph)
    except Exception as exc:
        warnings.warn(f"Compile unavailable ({exc}), using eager")
        return model
