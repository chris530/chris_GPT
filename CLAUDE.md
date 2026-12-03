# chris-gpt

A small character-level GPT (decoder-only transformer) trained from scratch with PyTorch on
Shakespeare's complete works. Built for learning, run entirely on a MacBook (Apple Silicon, M3 Max).

## Environment

- Python is managed by **uv**, pinned to 3.12 (`.python-version`). Homebrew's default python3 is 3.15,
  which PyTorch may not support — always go through `uv run`, never bare `python3`.
- Install / update deps: `uv sync`
- Device is auto-selected: `cuda` > `mps` (Apple GPU) > `cpu`. On this Mac it should print `device=mps`.

## Commands

The `Makefile` wraps everything — `make` lists targets. Common ones:

```bash
make quick                         # tiny train + sample (pipeline check)
make train                         # PRESET=small by default -> checkpoints/small.pt
make train PRESET=medium
make sample PROMPT="HAMLET" TOKENS=1000 TEMP=0.6 SEED=1   # uses checkpoints/$(PRESET).pt
```

Underlying commands:

```bash
uv run python -m chris_gpt.train --preset tiny            # ~5s smoke test
uv run python -m chris_gpt.train --preset small           # main run, ~10M params
uv run python -m chris_gpt.train --preset medium          # ~25M params, longer context, ~1 hr
uv run python -m chris_gpt.sample --prompt "ROMEO" --tokens 500
```

Useful flags:
- train: `--max-iters N`, `--out checkpoints/<name>.pt`, `--data path/to/corpus.txt`, `--device cpu`
- sample: `--ckpt`, `--temperature` (0.8 default; lower = safer), `--top-k`, `--seed`

## Layout

- `src/chris_gpt/config.py` — `ModelConfig` / `TrainConfig` (frozen dataclasses) and the `PRESETS` dict.
  Add new sizes here rather than adding CLI flags for every hyperparameter.
- `src/chris_gpt/data.py` — dataset download + cleaning, `CharTokenizer`, `get_batch`.
- `src/chris_gpt/model.py` — the GPT: token+position embeddings, pre-norm blocks, causal attention via
  `F.scaled_dot_product_attention`, tied output head, `generate()`.
- `src/chris_gpt/train.py` — AdamW, warmup + cosine LR, periodic eval; saves the best-val-loss checkpoint.
- `src/chris_gpt/sample.py` — load checkpoint and generate.
- `src/chris_gpt/serve.py` — Ollama/OpenAI-compatible HTTP server (see Serving).
- `agentgateway/config.yaml` — agentgateway LLM proxy config in front of the server.
- `src/chris_gpt/checkpoint.py` — checkpoint stores weights, model config, and the tokenizer vocab, so a
  checkpoint is self-contained.

## Data

- Source: https://github.com/cobanov/shakespeare-dataset — the Folger Shakespeare Library digital
  editions (42 plays/poems). Downloaded on first train into `data/shakespeare.txt` (~5.3 MB, 84 chars).
- Cleaning (`clean_folger_text`): CRLF -> LF, drop each file's 7-line Folger metadata header.
- To re-download/re-clean: delete `data/shakespeare.txt` and train again.
- Validation split is the last 10% of the concatenated text (i.e. the last few works alphabetically).
- **License: CC BY-NC 3.0** — fine for personal/learning use; no commercial use without Folger's permission.
- Any UTF-8 text file works via `--data`; the vocab is built from whatever characters it contains.

## Checkpoints (`.pt` files)

A `.pt` file is a PyTorch checkpoint written with `torch.save()`. Ours is a dict with:

| key | contents |
|-----|----------|
| `model_state` | the learned weights, as named tensors (e.g. `tok_emb.weight` (84, 128)); nearly all of the file size |
| `model_config` | layers/heads/embedding size/context length, so the right-shaped model can be rebuilt |
| `chars` | the vocab, so `sample` can turn token ids back into text |
| `step`, `val_loss` | when it was saved and how good it was |

- Self-contained: sampling needs only the `.pt`, not the dataset or any settings.
- Size ≈ params × 4 bytes (fp32): `tiny.pt` ≈ 1.6 MB, `small.pt` ≈ 41 MB.
- One file per preset: `checkpoints/<preset>.pt`, so runs don't overwrite each other.
- Saved **only when val loss improves**, at each eval (every `eval_interval` steps, starting at step 0).
  The file always holds the best model so far — stopping a run early still keeps the best one.
- Never commit them (`checkpoints/` is gitignored).
- `.pt` is pickle-based and can execute code on load. `load_checkpoint` uses `weights_only=True`;
  keep it that way, and only load checkpoints from trusted sources.
- This is the artifact to convert later for hosting elsewhere (e.g. Ollama / llama.cpp).

## Watching a run

- `make sample PRESET=<preset>` works **mid-training** — it reads the best checkpoint so far, so you
  can watch output go from gibberish to Shakespeare-ish.
- Log line: `step | train loss | val loss | elapsed`. Watch the `val` column.
- Healthy: train and val fall together, val a little above train.
- Overfitting: train keeps falling while val flattens or rises (gap > ~0.15 and growing) — the model
  is memorizing. Fix with higher dropout, a smaller preset, or more data.

## Serving (Ollama API + agentgateway)

Real Ollama can't load `.pt` files (it needs GGUF and only knows standard architectures/tokenizers), so
`src/chris_gpt/serve.py` is a FastAPI server that **speaks Ollama's API** for `checkpoints/*.pt`:

- native Ollama: `/api/tags`, `/api/show`, `/api/generate`, `/api/chat` (NDJSON streaming)
- OpenAI-compatible: `/v1/models`, `/v1/chat/completions` (SSE streaming, ends with `data: [DONE]`)

Each `checkpoints/<name>.pt` is model `<name>` (`<name>:latest` also accepted). Port **11435** so it
never clashes with a real Ollama on 11434. Checkpoints reload automatically when retrained.

### No real Ollama involved — the Python server pretends to be Ollama

The `.pt` files are never converted, and the Ollama server never runs (nothing listens on 11434).
Ollama has two halves: an **engine** (llama.cpp, loads GGUF — can't read our `.pt`) and an **API**
(HTTP routes clients talk to). We kept PyTorch as the engine and imitated only the API. Clients only
see HTTP, so they can't tell the difference.

What's actually running:

| process | port | role |
|---------|------|------|
| `chris_gpt.serve` (Python) | 127.0.0.1:11435 | the model: loads `.pt`, generates on the M3 Max GPU |
| `agentgateway` | *:4000 | gateway: forwards to :11435 |
| *(nothing)* | 11434 | real Ollama's port — not running, not needed |

Request path: `curl → agentgateway (:4000) → chris_gpt.serve (:11435) → PyTorch → GPU`

"Ollama" shows up in three places, none of which is the Ollama server:
1. agentgateway's `provider: ollama` — just a preset meaning "speak the Ollama/OpenAI API to this backend";
   `baseUrl` redirects it from 11434 to 11435.
2. The `ollama` CLI (`/opt/homebrew/bin/ollama`) — only a client. With `OLLAMA_HOST=127.0.0.1:11435`
   it sends HTTP to chris-gpt, prints the reply, and exits.
3. "Ollama-compatible" — describes chris-gpt's API: same routes and JSON shapes.

This imitation pattern is standard for LLM APIs: Ollama itself imitates OpenAI's `/v1/chat/completions`,
as do vLLM, LM Studio and llama.cpp's server. It's why agentgateway fits: swap the backend (real Ollama,
OpenAI, Anthropic) in `agentgateway/config.yaml` and client calls don't change.

To run in *real* Ollama you'd have to convert `.pt` → GGUF: rename weights to GPT-2's layout (our
architecture is very close), write them with llama.cpp's `gguf` library, and solve the tokenizer
mismatch (GPT-2 expects byte-level BPE; our vocab is 84 raw characters). Doable, not done.

**Network exposure:** agentgateway binds all interfaces (`*:4000`), so anyone on the same network can
reach chris-gpt through it with no auth. chris-gpt itself binds 127.0.0.1 only.

### Test commands

```bash
# through agentgateway
curl -s http://localhost:4000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "small", "messages": [{"role": "user", "content": "ROMEO"}], "max_tokens": 300, "temperature": 0.7}' \
  | jq -r '.choices[0].message.content'

# streaming through agentgateway
curl -sN http://localhost:4000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "small", "messages": [{"role": "user", "content": "HAMLET"}], "max_tokens": 200, "stream": true}'

# direct to chris-gpt: Ollama-style, and list models
curl -s http://localhost:11435/api/generate -d '{"model": "small", "prompt": "MACBETH", "stream": false, "options": {"num_predict": 200}}'
curl -s http://localhost:11435/v1/models
```

### Running it

```bash
make serve                              # terminal 1: chris-gpt on :11435
make gateway                            # terminal 2: agentgateway on :4000 -> :11435
make ask PROMPT="ROMEO"                 # direct, /v1/chat/completions
make ask-gateway PROMPT="HAMLET"        # through agentgateway
make ask-ollama PROMPT="JULIET"         # the real `ollama` CLI (OLLAMA_HOST=127.0.0.1:11435)
OLLAMA_HOST=127.0.0.1:11435 ollama list
```

**agentgateway** (`agentgateway/config.yaml`, uses the locally installed `agentgateway` binary, v1.5.0):
its `ollama` provider calls the OpenAI-compatible `/v1/chat/completions`, defaulting to
`http://localhost:11434/v1`; `params.baseUrl: http://localhost:11435/v1` points it at chris-gpt.
Gateway logs show `endpoint=localhost:11435 gen_ai.provider.name=ollama` plus token usage.

Server behavior worth knowing:
- Chat requests continue the text of the **last message** — a character model has no chat template.
- Prompt characters outside the vocab (emoji, curly quotes) are silently dropped.
- Output length capped at 2000 tokens (`MAX_NEW_TOKENS`); Ollama's `num_predict: -1` maps to the cap.
  `temperature: 0` = greedy. Generation is serialized with a lock (one request at a time on the GPU).
- Usage counts are characters (1 char = 1 token for this model).
- Binds to 127.0.0.1 by default; `make serve HOST=0.0.0.0` exposes it on the network (no auth!).
- Compatibility quirks fixed against the real `ollama` CLI: it health-checks with `HEAD /`, and
  `ollama list` crashes without a `digest` in `/api/tags`.

## What "good" looks like (val loss, nats/char)

| preset | params | rough val loss | output |
|--------|--------|----------------|--------|
| untrained | — | ~4.4 (= ln 84) | random characters |
| tiny | 0.4M | ~2.2 | speaker names + line shape, gibberish words |
| small | 10.8M | **1.287** (measured, best at step 4750/5000) | real words, plausible verse and speaker turns, little meaning |

If train loss keeps falling while val loss rises, the model is overfitting: raise dropout or use a smaller preset.

## Conventions

- Configs are frozen dataclasses; derive variants with `dataclasses.replace`, don't mutate.
- `data/*.txt` and `checkpoints/` are gitignored — never commit weights or the corpus.
- No test suite by choice — verify changes with `make quick` (and `make serve` + `make ask` for the server).
