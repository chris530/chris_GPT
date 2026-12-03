# chris-gpt — common tasks. Run `make` or `make help` to list them.
# Override variables on the command line, e.g.:
#   make train PRESET=medium
#   make sample PROMPT="HAMLET" TOKENS=1000 TEMP=0.6

PRESET ?= small
CKPT   ?= checkpoints/$(PRESET).pt
PROMPT ?= ROMEO
TOKENS ?= 500
TEMP   ?= 0.8
SEED   ?=

# Serving: chris-gpt speaks the Ollama API on PORT (11435 so it never clashes with real Ollama on 11434);
# agentgateway listens on GATEWAY_PORT and forwards to it (see agentgateway/config.yaml).
HOST         ?= 127.0.0.1
PORT         ?= 11435
GATEWAY_PORT ?= 4000
GATEWAY_CFG  ?= agentgateway/config.yaml

RUN := uv run python -m chris_gpt
SEED_FLAG := $(if $(SEED),--seed $(SEED),)
CHAT_BODY = '{"model":"$(PRESET)","messages":[{"role":"user","content":"$(PROMPT)"}],"max_tokens":$(TOKENS),"temperature":$(TEMP)}'

.DEFAULT_GOAL := help
.PHONY: help install check-device data train train-tiny train-small train-medium sample quick clean clean-data \
        serve models ask ask-ollama gateway ask-gateway

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Variables: PRESET=$(PRESET) CKPT=$(CKPT) PROMPT=$(PROMPT) TOKENS=$(TOKENS) TEMP=$(TEMP) SEED=$(SEED)"

install: ## Install Python 3.12 + PyTorch deps with uv
	uv sync

check-device: ## Confirm PyTorch sees the Apple GPU (MPS)
	@uv run python -c "import torch; print('torch', torch.__version__, '| mps available:', torch.backends.mps.is_available())"

data: ## Download + clean the Shakespeare dataset
	@uv run python -c "from chris_gpt.data import prepare_shakespeare; prepare_shakespeare()"

train: ## Train with PRESET (default: small), saves to CKPT
	$(RUN).train --preset $(PRESET) --out $(CKPT)

train-tiny: ## ~5s smoke-test run
	$(MAKE) train PRESET=tiny

train-small: ## ~10M param run
	$(MAKE) train PRESET=small

train-medium: ## ~25M param run, longer context (~1 hr)
	$(MAKE) train PRESET=medium

sample: ## Generate text from CKPT (PROMPT, TOKENS, TEMP, SEED)
	$(RUN).sample --ckpt $(CKPT) --prompt "$(PROMPT)" --tokens $(TOKENS) --temperature $(TEMP) $(SEED_FLAG)

quick: train-tiny ## Tiny train + sample: full pipeline check
	$(MAKE) sample PRESET=tiny TOKENS=200

serve: ## Serve checkpoints/*.pt over the Ollama API on PORT (default 11435)
	$(RUN).serve --host $(HOST) --port $(PORT)

models: ## List models the server exposes
	@curl -s http://$(HOST):$(PORT)/v1/models | python3 -m json.tool

ask: ## Ask the server directly via OpenAI-style /v1/chat/completions
	@curl -s http://$(HOST):$(PORT)/v1/chat/completions -H 'Content-Type: application/json' -d $(CHAT_BODY) \
		| python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])"

ask-ollama: ## Use the real `ollama` CLI against chris-gpt (native /api/*)
	OLLAMA_HOST=$(HOST):$(PORT) ollama run $(PRESET) "$(PROMPT)"

gateway: ## Run agentgateway on GATEWAY_PORT in front of chris-gpt
	agentgateway -f $(GATEWAY_CFG)

ask-gateway: ## Ask chris-gpt *through* agentgateway
	@curl -s http://localhost:$(GATEWAY_PORT)/v1/chat/completions -H 'Content-Type: application/json' -d $(CHAT_BODY) \
		| python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])"

clean: ## Delete trained checkpoints
	rm -rf checkpoints/

clean-data: ## Delete the prepared dataset (re-downloads on next train)
	rm -f data/shakespeare.txt
