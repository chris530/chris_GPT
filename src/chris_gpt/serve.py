"""Serve chris-gpt checkpoints over an Ollama-compatible HTTP API.

Mirrors both of Ollama's APIs:
  - native:            /api/tags, /api/show, /api/generate, /api/chat
  - OpenAI-compatible: /v1/models, /v1/chat/completions  (what agentgateway's `ollama` provider calls)

Every checkpoints/<name>.pt is exposed as model "<name>" (clients may also send "<name>:latest").

Usage:
    uv run python -m chris_gpt.serve --port 11435
    curl localhost:11435/api/generate -d '{"model": "small", "prompt": "ROMEO", "stream": false}'
    curl localhost:11435/v1/chat/completions -d '{"model": "small", "messages": [{"role": "user", "content": "ROMEO"}]}'
"""

import argparse
import hashlib
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from chris_gpt.checkpoint import load_checkpoint, pick_device
from chris_gpt.data import CharTokenizer
from chris_gpt.model import GPT

API_VERSION = "0.1.0"
MAX_NEW_TOKENS = 2000
DEFAULT_NEW_TOKENS = 300


class Options(BaseModel):
    """Subset of Ollama's options; unknown keys (num_ctx, ...) are ignored."""

    num_predict: int = DEFAULT_NEW_TOKENS
    temperature: float = 0.8
    top_k: int = Field(default=40, ge=1)
    seed: int | None = None

    @field_validator("num_predict")
    @classmethod
    def clamp_num_predict(cls, v: int) -> int:
        # Ollama uses -1 for "unlimited"; cap it so one request can't run forever.
        return MAX_NEW_TOKENS if v < 1 else min(v, MAX_NEW_TOKENS)


class GenerateRequest(BaseModel):
    model: str
    prompt: str = ""
    stream: bool = True
    options: Options = Field(default_factory=Options)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    stream: bool = True
    options: Options = Field(default_factory=Options)


class ShowRequest(BaseModel):
    model: str = ""
    name: str = ""  # older clients send "name"


class OpenAIMessage(BaseModel):
    role: str
    # OpenAI allows a plain string or a list of typed parts ([{"type": "text", "text": ...}, ...]).
    content: str | list[dict] | None = None

    def text(self) -> str:
        if isinstance(self.content, list):
            return "".join(part.get("text", "") for part in self.content if part.get("type") == "text")
        return self.content or ""


class ChatCompletionRequest(BaseModel):
    """Subset of OpenAI's chat completions request; unknown fields are ignored."""

    model: str
    messages: list[OpenAIMessage] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 0.8
    top_k: int = Field(default=40, ge=1)  # not standard OpenAI, but commonly accepted
    seed: int | None = None

    def to_options(self) -> Options:
        num_predict = self.max_completion_tokens or self.max_tokens or DEFAULT_NEW_TOKENS
        return Options(num_predict=num_predict, temperature=self.temperature, top_k=self.top_k, seed=self.seed)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelRegistry:
    """Loads checkpoints on demand and reloads them when the file changes (e.g. after retraining)."""

    def __init__(self, ckpt_dir: Path, device: str):
        self.ckpt_dir = ckpt_dir
        self.device = device
        self._cache: dict[str, tuple[float, GPT, CharTokenizer]] = {}
        self._gen_lock = threading.Lock()  # one generation at a time on the GPU

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.ckpt_dir.glob("*.pt"))

    def resolve(self, requested: str) -> str:
        name = requested.removesuffix(":latest")
        if name not in self.names():  # also rejects path tricks like "../x"
            available = ", ".join(self.names()) or "none — train one first"
            raise HTTPException(404, f"model '{requested}' not found. Available: {available}")
        return name

    def get(self, name: str) -> tuple[GPT, CharTokenizer]:
        path = self.ckpt_dir / f"{name}.pt"
        mtime = path.stat().st_mtime
        cached = self._cache.get(name)
        if cached is None or cached[0] != mtime:
            model, tokenizer, _ = load_checkpoint(path, self.device)
            self._cache = {**self._cache, name: (mtime, model, tokenizer)}
        _, model, tokenizer = self._cache[name]
        return model, tokenizer

    def stream_text(self, name: str, prompt: str, opts: Options) -> Iterator[str]:
        model, tokenizer = self.get(name)
        # Drop characters the model never saw (emoji, curly quotes from chat UIs, ...).
        known = set(tokenizer.chars)
        clean = "".join(ch for ch in prompt if ch in known) or "\n"
        idx = torch.tensor([tokenizer.encode(clean)], dtype=torch.long, device=self.device)
        # Ollama treats temperature 0 as greedy decoding.
        temperature, top_k = (1.0, 1) if opts.temperature <= 0 else (opts.temperature, opts.top_k)
        with self._gen_lock:
            if opts.seed is not None:
                torch.manual_seed(opts.seed)
            for token_id in model.stream_tokens(idx, opts.num_predict, temperature, top_k):
                yield tokenizer.decode([token_id])


def _respond(
    pieces: Iterator[str], stream: bool, model: str, wrap: Callable[[str], dict]
) -> StreamingResponse | dict:
    """Shape output as Ollama does: NDJSON chunks when streaming, one JSON object otherwise."""
    start = time.perf_counter_ns()

    def final(count: int, text: str) -> dict:
        return {
            "model": model,
            "created_at": _now(),
            **wrap(text),
            "done": True,
            "done_reason": "length",
            "eval_count": count,
            "total_duration": time.perf_counter_ns() - start,
        }

    if not stream:
        text = "".join(pieces)
        return final(len(text), text)

    def ndjson() -> Iterator[str]:
        count = 0
        for piece in pieces:
            count += 1
            yield json.dumps({"model": model, "created_at": _now(), **wrap(piece), "done": False}) + "\n"
        yield json.dumps(final(count, "")) + "\n"

    return StreamingResponse(ndjson(), media_type="application/x-ndjson")


def _respond_openai(pieces: Iterator[str], stream: bool, model: str, prompt_tokens: int) -> StreamingResponse | dict:
    """Shape output as OpenAI chat completions: SSE chunks ending in [DONE], or one JSON object."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    def usage(completion_tokens: int) -> dict:
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    def envelope(obj: str, choice: dict, **extra) -> dict:
        return {"id": completion_id, "object": obj, "created": created, "model": model, "choices": [choice], **extra}

    if not stream:
        text = "".join(pieces)
        choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}
        return envelope("chat.completion", choice, usage=usage(len(text)))

    def sse() -> Iterator[str]:
        chunk = "chat.completion.chunk"
        yield f"data: {json.dumps(envelope(chunk, {'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}))}\n\n"
        count = 0
        for piece in pieces:
            count += 1
            yield f"data: {json.dumps(envelope(chunk, {'index': 0, 'delta': {'content': piece}, 'finish_reason': None}))}\n\n"
        final = envelope(chunk, {"index": 0, "delta": {}, "finish_reason": "length"}, usage=usage(count))
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


def create_app(ckpt_dir: Path, device: str) -> FastAPI:
    registry = ModelRegistry(ckpt_dir, device)
    app = FastAPI(title="chris-gpt", version=API_VERSION)

    # The ollama CLI health-checks with HEAD / before every command.
    @app.api_route("/", methods=["GET", "HEAD"], response_class=PlainTextResponse)
    def root() -> str:
        return "chris-gpt is running (Ollama-compatible API)"

    @app.get("/api/version")
    def version() -> dict:
        return {"version": API_VERSION}

    @app.get("/api/tags")
    def tags() -> dict:
        models = []
        for name in registry.names():
            stat = (ckpt_dir / f"{name}.pt").stat()
            # `ollama list` prints digest[:12] and crashes without one. A real content hash would mean
            # reading the whole file per request, so fingerprint name/mtime/size: it changes on retrain.
            fingerprint = hashlib.sha256(f"{name}:{stat.st_mtime_ns}:{stat.st_size}".encode()).hexdigest()
            models.append({
                "name": f"{name}:latest",
                "model": f"{name}:latest",
                "digest": fingerprint,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "size": stat.st_size,
                "details": {"family": "chris-gpt", "format": "pt"},
            })
        return {"models": models}

    @app.post("/api/show")
    def show(req: ShowRequest) -> dict:
        name = registry.resolve(req.model or req.name)
        model, tokenizer = registry.get(name)
        return {
            "modelfile": "",
            "parameters": "",
            "template": "{{ .Prompt }}",
            "details": {
                "family": "chris-gpt",
                "format": "pt",
                "parameter_size": f"{model.num_params() / 1e6:.1f}M",
            },
            "model_info": {"context_length": model.cfg.block_size, "vocab_size": tokenizer.vocab_size},
            "capabilities": ["completion"],
        }

    @app.post("/api/generate")
    def generate(req: GenerateRequest):
        name = registry.resolve(req.model)
        pieces = registry.stream_text(name, req.prompt, req.options)
        return _respond(pieces, req.stream, req.model, lambda text: {"response": text})

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        # A character model has no chat format: continue the text of the latest message.
        name = registry.resolve(req.model)
        pieces = registry.stream_text(name, req.messages[-1].content, req.options)
        return _respond(
            pieces, req.stream, req.model, lambda text: {"message": {"role": "assistant", "content": text}}
        )

    @app.get("/v1/models")
    def openai_models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": int((ckpt_dir / f"{name}.pt").stat().st_mtime),
                    "owned_by": "chris-gpt",
                }
                for name in registry.names()
            ],
        }

    @app.post("/v1/chat/completions")
    def openai_chat(req: ChatCompletionRequest):
        name = registry.resolve(req.model)
        prompt = req.messages[-1].text()
        pieces = registry.stream_text(name, prompt, req.to_options())
        # One character = one token for this model.
        return _respond_openai(pieces, req.stream, req.model, prompt_tokens=len(prompt))

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Serve chris-gpt over an Ollama-compatible API")
    p.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to expose on your network")
    p.add_argument("--port", type=int, default=11435, help="11435 avoids clashing with real Ollama (11434)")
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--device", default=pick_device())
    args = p.parse_args()

    if not args.ckpt_dir.is_dir():
        raise SystemExit(f"Checkpoint dir {args.ckpt_dir} not found. Train first: make train")
    print(f"Serving {args.ckpt_dir}/*.pt on http://{args.host}:{args.port} (device={args.device})")
    uvicorn.run(create_app(args.ckpt_dir, args.device), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
