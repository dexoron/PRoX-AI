import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from common import EOT, assemble_chat, load_tokenizer
from model import Config, PRESETS, PRoXAI


def load_data(path, tokenizer, seq_len):
    samples = []

    with open(path, encoding="utf-8") as file:
        for line in file:
            messages = json.loads(line)["messages"]

            roles = [m["role"] for m in messages]
            contents = [
                e.ids
                for e in tokenizer.encode_batch(
                    [m["content"].strip() for m in messages],
                    add_special_tokens=False,
                )
            ]

            result = assemble_chat(roles, contents, seq_len + 1)

            if result is None:
                continue

            ids, mask = result

            x = ids[:-1]
            y = [token if valid else -100 for token, valid in zip(ids[1:], mask[1:])]

            if any(t != -100 for t in y):
                samples.append((x, y))

    print(f"{path}: {len(samples)} usable samples")

    if not samples:
        raise RuntimeError(f"No usable samples: {path}")

    return samples


def collate(samples):
    length = max(len(x) for x, _ in samples)

    x = torch.full((len(samples), length), EOT, dtype=torch.long)
    y = torch.full((len(samples), length), -100, dtype=torch.long)

    for i, (ids, targets) in enumerate(samples):
        x[i, : len(ids)] = torch.tensor(ids)
        y[i, : len(targets)] = torch.tensor(targets)

    return x, y


def distill_loss(student, teacher, x, y, args):
    valid = y != -100
    targets = y[valid]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            teacher_hidden = teacher._encode_hidden(x)[valid]

        student_hidden = student._encode_hidden(x, targets=y)[valid]

        def chunk_loss(sh, th, labels):
            student_logits = student.lm_head(sh).float()

            with torch.no_grad():
                teacher_logits = teacher.lm_head(th).float()

            ce = F.cross_entropy(
                student_logits,
                labels,
                reduction="sum",
            )

            temperature = args.temperature

            kl = (
                F.kl_div(
                    F.log_softmax(student_logits / temperature, dim=-1),
                    F.softmax(teacher_logits / temperature, dim=-1),
                    reduction="sum",
                )
                * temperature**2
            )

            return ce, kl

        ce_sum = torch.zeros((), device=x.device)
        kl_sum = torch.zeros((), device=x.device)

        for start in range(0, targets.numel(), args.head_chunk):
            end = start + args.head_chunk

            inputs = (
                student_hidden[start:end],
                teacher_hidden[start:end],
                targets[start:end],
            )

            if student.training:
                ce, kl = checkpoint(
                    chunk_loss,
                    *inputs,
                    use_reentrant=False,
                )
            else:
                ce, kl = chunk_loss(*inputs)

            ce_sum = ce_sum + ce
            kl_sum = kl_sum + kl

    loss = (1 - args.alpha) * ce_sum + args.alpha * kl_sum

    return loss, ce_sum.detach(), kl_sum.detach()


@torch.no_grad()
def evaluate(student, teacher, loader, args):
    student.eval()

    total_ce = 0.0
    total_kl = 0.0
    total_tokens = 0

    for x, y in loader:
        total_tokens += int((y != -100).sum())
        x = x.cuda()
        y = y.cuda()

        _, ce, kl = distill_loss(student, teacher, x, y, args)

        total_ce += ce
        total_kl += kl

    student.train()

    return (
        float(total_ce) / total_tokens,
        float(total_kl) / total_tokens,
    )


def save_checkpoint(path, student, optimizer, step, args):
    temp = path.with_suffix(".tmp")

    torch.save(
        {
            "model": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": student.cfg.to_dict(),
            "step": step,
            "total_steps": args.steps,
            "stage": "distill",
            "distill_args": vars(args),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        },
        temp,
    )

    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--teacher",
        default="data/teacher/pytorch/fluorite.pt",
    )
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--data-dir", default="data/distill")
    parser.add_argument("--out-dir", default="checkpoints/calcite/distill")
    parser.add_argument("--resume", default=None)

    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--head-chunk", type=int, default=128)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.7)

    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required")

    if not 0 <= args.alpha <= 1 or args.temperature <= 0:
        parser.error("Invalid alpha or temperature")

    if (
        min(
            args.steps,
            args.micro_batch,
            args.grad_accum,
            args.head_chunk,
            args.eval_every,
            args.save_every,
            args.seq_len,
        )
        <= 0
    ):
        parser.error("Integer training arguments must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(out / "tensorboard"))
    tokenizer = load_tokenizer(args.tokenizer)

    print("Loading Fluorite teacher...")

    ckpt = torch.load(
        args.teacher,
        map_location="cpu",
        weights_only=True,
    )

    teacher = PRoXAI(Config(**ckpt["config"]))
    teacher.load_state_dict(ckpt["model"], strict=True)

    teacher.requires_grad_(False)
    teacher.eval()
    teacher.cuda()

    del ckpt

    student = PRoXAI(Config(**PRESETS["calcite"])).cuda()
    student.grad_checkpoint = True

    if args.seq_len > min(student.cfg.max_seq_len, teacher.cfg.max_seq_len):
        parser.error("Sequence length exceeds model context")

    if not (
        tokenizer.get_vocab_size() == student.cfg.vocab_size == teacher.cfg.vocab_size
    ):
        raise RuntimeError("Vocabulary size mismatch")

    optimizer = student.configure_optimizer(
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        device_type="cuda",
    )

    start_step = 0

    if args.resume:
        ckpt = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=True,
        )

        student.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]

        if "rng" in ckpt:
            torch.set_rng_state(ckpt["rng"])
            torch.cuda.set_rng_state(ckpt["cuda_rng"])

        del ckpt

    print(f"Teacher: {teacher.num_params():,} parameters")
    print(f"Student: {student.num_params():,} parameters")

    data_dir = Path(args.data_dir)

    train = load_data(data_dir / "train.jsonl", tokenizer, args.seq_len)
    validation = load_data(data_dir / "validation.jsonl", tokenizer, args.seq_len)

    val_loader = DataLoader(
        validation,
        batch_size=args.micro_batch,
        collate_fn=collate,
    )

    # Deterministic sampling for each optimizer step.
    # This also makes resuming independent of DataLoader state.
    def get_batches(step):
        rng = random.Random(args.seed + step)

        return [
            collate([train[rng.randrange(len(train))] for _ in range(args.micro_batch)])
            for _ in range(args.grad_accum)
        ]

    metrics_path = out / "metrics.csv"

    with metrics_path.open(
        "a" if args.resume else "w",
        newline="",
    ) as file:
        metrics = csv.writer(file)

        if file.tell() == 0:
            metrics.writerow(
                [
                    "step",
                    "loss",
                    "ce",
                    "kl",
                    "tokens_per_sec",
                    "supervised_tokens",
                    "vram_mib",
                    "val_ce",
                    "val_kl",
                ]
            )

        student.train()

        for step in range(start_step + 1, args.steps + 1):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            started = time.perf_counter()

            batches = get_batches(step)
            supervised = sum((y != -100).sum().item() for _, y in batches)

            processed = sum(x.numel() for x, _ in batches)

            optimizer.zero_grad(set_to_none=True)

            total_ce = 0.0
            total_kl = 0.0

            for x, y in batches:
                x = x.cuda()
                y = y.cuda()

                loss, ce, kl = distill_loss(student, teacher, x, y, args)

                (loss / supervised).backward()

                total_ce += ce
                total_kl += kl

            torch.nn.utils.clip_grad_norm_(
                student.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - started
            speed = processed / elapsed

            vram = torch.cuda.max_memory_allocated() / 1024**2

            ce, kl = (torch.stack((total_ce, total_kl)) / supervised).tolist()

            loss = (1 - args.alpha) * ce + args.alpha * kl

            writer.add_scalar("train/loss", loss, step)
            writer.add_scalar("train/ce", ce, step)
            writer.add_scalar("train/kl", kl, step)
            writer.add_scalar("perf/tokens_per_sec", speed, step)
            writer.add_scalar("perf/vram_mib", vram, step)

            print(
                f"step {step:5d}/{args.steps} | "
                f"loss {loss:.4f} | "
                f"CE {ce:.4f} | KL {kl:.4f} | "
                f"{speed:.0f} tok/s | "
                f"VRAM {vram:.0f} MiB",
                flush=True,
            )

            val_ce = None
            val_kl = None

            if step % args.eval_every == 0 or step == args.steps:
                val_ce, val_kl = evaluate(student, teacher, val_loader, args)

                writer.add_scalar("val/ce", val_ce, step)
                writer.add_scalar("val/kl", val_kl, step)

                print(f"Validation: CE={val_ce:.4f}, KL={val_kl:.4f}")

            metrics.writerow(
                [
                    step,
                    loss,
                    ce,
                    kl,
                    speed,
                    supervised,
                    vram,
                    val_ce,
                    val_kl,
                ]
            )
            file.flush()

            if step % args.save_every == 0:
                save_checkpoint(
                    out / "latest.pt",
                    student,
                    optimizer,
                    step,
                    args,
                )

        save_checkpoint(
            out / "final.pt",
            student,
            optimizer,
            args.steps,
            args,
        )

    writer.close()
    print("Distillation complete")


if __name__ == "__main__":
    main()
