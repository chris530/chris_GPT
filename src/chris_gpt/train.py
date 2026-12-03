"""Train a character-level GPT.

Usage:
    uv run python -m chris_gpt.train --preset tiny     # ~1 min smoke test
    uv run python -m chris_gpt.train --preset small    # main Shakespeare run
"""

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from chris_gpt.checkpoint import pick_device, save_checkpoint
from chris_gpt.config import PRESETS, TrainConfig, get_preset
from chris_gpt.data import CharTokenizer, DEFAULT_DATA_PATH, get_batch, prepare_shakespeare, train_val_split
from chris_gpt.model import GPT


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to min_lr."""
    if step < cfg.warmup_iters:
        return cfg.learning_rate * (step + 1) / cfg.warmup_iters
    progress = (step - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(model: GPT, splits: dict[str, torch.Tensor], cfg: TrainConfig, device: str) -> dict[str, float]:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg.eval_iters)
        for i in range(cfg.eval_iters):
            x, y = get_batch(data, model.cfg.block_size, cfg.batch_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a character-level GPT")
    p.add_argument("--preset", choices=list(PRESETS), default="small")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Plain-text training corpus")
    p.add_argument("--out", type=Path, default=Path("checkpoints/ckpt.pt"))
    p.add_argument("--max-iters", type=int, help="Override the preset's iteration count")
    p.add_argument("--device", default=pick_device())
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.data == DEFAULT_DATA_PATH:
        prepare_shakespeare(args.data)
    elif not args.data.exists():
        raise SystemExit(f"Data file not found: {args.data}")

    text = args.data.read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    model_cfg, train_cfg = get_preset(args.preset, tokenizer.vocab_size)
    if args.max_iters is not None:
        train_cfg = replace(train_cfg, max_iters=args.max_iters)

    torch.manual_seed(train_cfg.seed)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_data, val_data = train_val_split(data)
    splits = {"train": train_data, "val": val_data}

    model = GPT(model_cfg).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )
    print(
        f"preset={args.preset} device={args.device} params={model.num_params() / 1e6:.2f}M "
        f"vocab={tokenizer.vocab_size} chars={len(data):,}"
    )

    best_val = float("inf")
    t0 = time.time()
    for step in range(train_cfg.max_iters + 1):
        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_iters:
            losses = estimate_loss(model, splits, train_cfg, args.device)
            print(
                f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| {time.time() - t0:.0f}s"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(args.out, model, tokenizer, step, best_val)
        if step == train_cfg.max_iters:
            break

        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, train_cfg)
        x, y = get_batch(train_data, model_cfg.block_size, train_cfg.batch_size, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

    print(f"Done. Best val loss {best_val:.4f}, checkpoint: {args.out}")


if __name__ == "__main__":
    main()
