---
name: train-chris-gpt
description: Train, evaluate, and sample from chris-gpt (the character-level PyTorch GPT in this repo). Use when the user asks to train the model, retrain, run a training preset, try a new dataset, compare runs, or generate text from a checkpoint.
---

# Train chris-gpt

Run everything through `uv run` (or the `Makefile` wrappers: `make quick`, `make train PRESET=...`,
`make sample PRESET=... PROMPT=...`) from the repo root. See CLAUDE.md for layout and background.

## 1. Pre-flight

```bash
uv sync
make check-device
```

If MPS is `False`, training will fall back to CPU (much slower) — tell the user.

## 2. Pick a preset

Ask the user only if it's unclear; otherwise default to `small`.

| preset | when | time on M3 Max |
|--------|------|----------------|
| `tiny` | checking the pipeline works | seconds |
| `small` | normal run | ~10–20 min |
| `medium` | better quality, longer context | ~1 hr |

New hyperparameters → add a preset in `src/chris_gpt/config.py`, don't hand-edit defaults.

## 3. Train

Name the checkpoint after the run so earlier runs aren't overwritten:

```bash
uv run python -m chris_gpt.train --preset small --out checkpoints/small.pt
```

- Runs longer than ~2 minutes: launch with Bash `run_in_background: true` and wait for the completion
  notification instead of polling.
- Custom corpus: `--data path/to/file.txt` (any UTF-8 text; vocab is built from it).
- Quick tweak of length only: `--max-iters N`.

## 4. Read the log

Each eval line: `step | train loss | val loss | elapsed`. Report to the user:
- final best val loss and where it plateaued
- whether val diverged from train (gap > ~0.15 and growing = overfitting → higher dropout / smaller model)
- reference points: random ≈ 4.4, tiny ≈ 2.2, small = 1.287 (measured)

## 5. Sample

```bash
uv run python -m chris_gpt.sample --ckpt checkpoints/small.pt --prompt "ROMEO" --tokens 500 --seed 1
```

Show the user a sample. Prompts work best as character names in CAPS on their own line, matching the
Folger format (e.g. `"HAMLET\n"`). Lower `--temperature` (0.5–0.7) for more coherent text.

## 6. Serve (optional)

New checkpoints are picked up automatically by a running server. To serve:

- `make serve` (run in background), then `make ask PRESET=<name> PROMPT=...`
- Through agentgateway: also `make gateway` (background), then `make ask-gateway PRESET=<name>`
- See CLAUDE.md → Serving for endpoints and the agentgateway config.

## Troubleshooting

- `ModuleNotFoundError: torch` → used bare python; use `uv run`.
- `Characters not in vocabulary` when sampling → prompt has a char the corpus lacks (e.g. curly quotes,
  emoji); simplify the prompt.
- Out of memory on MPS → lower `batch_size` or `block_size` in a new preset.
- Stale/odd data → delete `data/shakespeare.txt` to force a fresh download and clean.
