"""Dataset preparation, character tokenizer, and batch sampling."""

import io
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch

# Folger Shakespeare complete works (CC BY-NC 3.0), packaged by github.com/cobanov/shakespeare-dataset
DATASET_TARBALL_URL = "https://codeload.github.com/cobanov/shakespeare-dataset/tar.gz/refs/heads/main"
DEFAULT_DATA_PATH = Path("data/shakespeare.txt")
FOLGER_HEADER_LINES = 7  # title, author, editors (2), library, url, created-on


def clean_folger_text(raw: str) -> str:
    """Normalize line endings and drop the Folger metadata header."""
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if len(lines) > FOLGER_HEADER_LINES and "Folger Shakespeare Library" in "\n".join(lines[:FOLGER_HEADER_LINES]):
        lines = lines[FOLGER_HEADER_LINES:]
    return "\n".join(lines).strip() + "\n"


def prepare_shakespeare(path: Path = DEFAULT_DATA_PATH) -> Path:
    """Download the complete works once and concatenate them into a single text file."""
    if path.exists():
        return path
    print(f"Downloading Shakespeare complete works -> {path} ...")
    try:
        with urllib.request.urlopen(DATASET_TARBALL_URL, timeout=60) as resp:
            payload = resp.read()
    except OSError as exc:
        raise RuntimeError(f"Failed to download dataset from {DATASET_TARBALL_URL}: {exc}") from exc

    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        members = sorted(
            (m for m in tar.getmembers() if m.isfile() and "/text/" in m.name and m.name.endswith(".txt")),
            key=lambda m: m.name,
        )
        if not members:
            raise RuntimeError("Dataset archive contained no text/*.txt files")
        works = [clean_folger_text(tar.extractfile(m).read().decode("utf-8")) for m in members]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(works), encoding="utf-8")
    print(f"Wrote {len(works)} works, {path.stat().st_size / 1e6:.1f} MB")
    return path


@dataclass(frozen=True)
class CharTokenizer:
    """Maps each unique character in the corpus to an integer id."""

    chars: tuple[str, ...]

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot build a tokenizer from empty text")
        return cls(chars=tuple(sorted(set(text))))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        stoi = {ch: i for i, ch in enumerate(self.chars)}
        unknown = set(text) - stoi.keys()
        if unknown:
            raise ValueError(f"Characters not in vocabulary: {sorted(unknown)!r}")
        return [stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


def train_val_split(data: torch.Tensor, val_fraction: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    n_train = int(len(data) * (1 - val_fraction))
    return data[:n_train], data[n_train:]


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random windows; targets are the inputs shifted one character right."""
    if len(data) <= block_size:
        raise ValueError(f"Dataset ({len(data)} tokens) must be longer than block_size ({block_size})")
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in starts])
    return x.to(device), y.to(device)
