"""Generate text from a trained checkpoint.

Usage:
    uv run python -m chris_gpt.sample --prompt "ROMEO" --tokens 500
"""

import argparse
from pathlib import Path

import torch

from chris_gpt.checkpoint import load_checkpoint, pick_device


def main() -> None:
    p = argparse.ArgumentParser(description="Sample text from a trained chris-gpt checkpoint")
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/ckpt.pt"))
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default=pick_device())
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tokenizer, meta = load_checkpoint(args.ckpt, args.device)
    print(f"# checkpoint step={meta['step']} val_loss={meta['val_loss']:.4f}\n")

    idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
