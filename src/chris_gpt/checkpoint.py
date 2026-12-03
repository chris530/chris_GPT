"""Save/load a trained model together with its config and tokenizer."""

from dataclasses import asdict
from pathlib import Path

import torch

from chris_gpt.config import ModelConfig
from chris_gpt.data import CharTokenizer
from chris_gpt.model import GPT


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def save_checkpoint(path: Path, model: GPT, tokenizer: CharTokenizer, step: int, val_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": asdict(model.cfg),
            "chars": list(tokenizer.chars),
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def load_checkpoint(path: Path, device: str) -> tuple[GPT, CharTokenizer, dict]:
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Train first: uv run python -m chris_gpt.train")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    tokenizer = CharTokenizer(chars=tuple(ckpt["chars"]))
    meta = {"step": ckpt["step"], "val_loss": ckpt["val_loss"]}
    return model, tokenizer, meta
