import torch


class MuonAdamW:
    """Keep distinct optimizer states and schedule both with the same multiplier."""

    def __init__(self, model, args, device_type):
        if not hasattr(torch.optim, "Muon"):
            raise ValueError("Muon requires a PyTorch build with torch.optim.Muon")
        matrices, decay, no_decay = [], [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 2 and name.startswith("layers.") and (
                ".attn." in name or ".ffn." in name
            ):
                matrices.append(param)
            elif param.ndim >= 2:
                decay.append(param)
            else:
                no_decay.append(param)
        self.muon = torch.optim.Muon(
            matrices, lr=args.muon_lr, momentum=args.muon_momentum,
            weight_decay=args.muon_weight_decay, ns_steps=args.muon_ns_steps,
            adjust_lr_fn=args.muon_adjust_lr,
        )
        self.adamw = torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95),
            fused=device_type == "cuda",
        )
        self.param_groups = self.adamw.param_groups + self.muon.param_groups

    def step(self):
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])
        self.param_groups = self.adamw.param_groups + self.muon.param_groups


def set_lr(optimizer, args, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr
    if isinstance(optimizer, MuonAdamW):
        factor = lr / args.lr if args.lr else 1.0
        for group in optimizer.muon.param_groups:
            group["lr"] = args.muon_lr * factor
