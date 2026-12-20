SHELL := /bin/bash
.DEFAULT_GOAL := help
RUN := uv run --no-sync
AGENT ?= concierge

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

.PHONY: setup
setup: ## Install everything (local speech models + WebRTC)
	uv sync --frozen --extra local --extra webrtc
	$(RUN) pre-commit install || true

.PHONY: models
models: ## Download Whisper + Piper models for AGENT
	$(RUN) echo-voice download-models configs/agents/$(AGENT).yaml

.PHONY: lint
lint: ## ruff + mypy + lockfile check
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests
	$(RUN) mypy
	uv lock --check

.PHONY: test
test: ## All tests (~30 s, no models or API keys)
	$(RUN) pytest -q

.PHONY: smoke
smoke: ## Real server + simulated callers + Twilio webhook, offline agent
	bash scripts/smoke.sh

.PHONY: dev
dev: ## Voice server with AGENT on http://localhost:8700 (open it in a browser)
	ECHO_DEFAULT_AGENT=$(AGENT) $(RUN) echo-voice serve --preload $(AGENT)

.PHONY: bench
bench: ## Simulated callers against a running server (voice-to-voice and barge-in latency)
	$(RUN) echo-voice bench --calls 8 --concurrency 4 --agent $(AGENT) --out reports/bench-$(AGENT).json

.PHONY: eval-turns
eval-turns: ## End-of-turn detector evaluation
	$(RUN) echo-voice eval-turns --detector heuristic
	$(RUN) echo-voice eval-turns --detector silence

.PHONY: up
up: ## docker compose: server + Prometheus + Grafana
	docker compose up -d --build

.PHONY: clean
clean: ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage reports
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
