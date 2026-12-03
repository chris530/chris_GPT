"""Model and training configuration, with named presets."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 65
    block_size: int = 256  # max context length in characters
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64
    max_iters: int = 5000
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 100
    seed: int = 1337


# "tiny":   smoke test, finishes in about a minute.
# "small":  ~10M params, the classic nanoGPT Shakespeare setup (~10-20 min on an M-series Mac).
# "medium": ~25M params, longer context; worth it on the full complete-works corpus (~1 hr).
PRESETS: dict[str, tuple[ModelConfig, TrainConfig]] = {
    "tiny": (
        ModelConfig(block_size=64, n_layer=2, n_head=4, n_embd=128, dropout=0.0),
        TrainConfig(batch_size=32, max_iters=500, eval_interval=100, eval_iters=20),
    ),
    "small": (ModelConfig(), TrainConfig()),
    "medium": (
        ModelConfig(block_size=512, n_layer=8, n_head=8, n_embd=512, dropout=0.1),
        TrainConfig(batch_size=32, max_iters=10000, learning_rate=6e-4, min_lr=6e-5, warmup_iters=200),
    ),
}


def get_preset(name: str, vocab_size: int) -> tuple[ModelConfig, TrainConfig]:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Choose from: {', '.join(PRESETS)}")
    model_cfg, train_cfg = PRESETS[name]
    return replace(model_cfg, vocab_size=vocab_size), train_cfg
