"""Streaming LLM for voice: text deltas flow to the sentence chunker as soon as they arrive.

`ClaudeLLM` streams from the Messages API with settings chosen for a conversational latency budget:
adaptive thinking at `low` effort (Claude Opus 5.5 always thinks; effort is the depth control), optional fast
mode (`speed="fast"`, up to ~2.5x output speed at premium pricing), a cached system prompt + tool list (top-level
automatic caching covers the growing conversation), the server-side refusal fallback, and client tools with
eager input streaming (inputs are validated before any tool runs).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger("echo.llm")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class TextDelta:
    text: str


@dataclass
class Completed:
    content: list[dict[str, Any]]
    stop_reason: str | None
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]


LLMEvent = TextDelta | Completed


class LLM(Protocol):
    def stream(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMEvent]: ...


class ClaudeLLM:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        effort: str = "low",
        max_tokens: int = 2048,
        fast_mode: bool = False,
        fallbacks: bool = True,
        client: Any = None,
    ) -> None:
        import anthropic

        self.client = client or anthropic.AsyncAnthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fast_mode = fast_mode
        self.fallbacks = fallbacks

    def params(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        p: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if tools:
            p["tools"] = [{**t, "eager_input_streaming": True} for t in tools]
        if self.fast_mode:
            p["speed"] = "fast"
        if self.fallbacks:
            p["betas"] = [FALLBACK_BETA]
            p["fallbacks"] = "default"
        return p

    async def stream(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMEvent]:
        params = self.params(system, messages, tools)
        async with self.client.beta.messages.stream(**params) as s:
            async for event in s:
                ev: Any = event
                if ev.type == "text":
                    yield TextDelta(ev.text)
            msg = await s.get_final_message()
        u = msg.usage
        yield Completed(
            content=[b.to_dict() for b in msg.content],
            stop_reason=msg.stop_reason,
            usage={
                "input": u.input_tokens or 0,
                "output": u.output_tokens or 0,
                "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
            },
        )


Policy = Callable[[list[dict[str, Any]]], "str | dict[str, Any]"]


class ScriptedLLM:
    """Deterministic replies streamed word by word. A policy may return {"tool": name, "input": {...}}."""

    def __init__(self, policy: Policy | None = None, *, ttft_s: float = 0.0, word_delay_s: float = 0.0) -> None:
        self.policy = policy or _echo_policy
        self.ttft_s = ttft_s
        self.word_delay_s = word_delay_s
        self.calls: list[list[dict[str, Any]]] = []

    async def stream(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AsyncIterator[LLMEvent]:
        self.calls.append(json.loads(json.dumps(messages)))
        if self.ttft_s:
            await asyncio.sleep(self.ttft_s)
        out = self.policy(messages)
        if isinstance(out, dict):
            block = {
                "type": "tool_use",
                "id": f"toolu_{len(self.calls):04d}",
                "name": out["tool"],
                "input": out.get("input", {}),
            }
            pre = out.get("say")
            content: list[dict[str, Any]] = []
            if pre:
                yield TextDelta(pre)
                content.append({"type": "text", "text": pre})
            yield Completed([*content, block], "tool_use")
            return
        words = out.split(" ")
        for i, w in enumerate(words):
            yield TextDelta(w + (" " if i < len(words) - 1 else ""))
            if self.word_delay_s:
                await asyncio.sleep(self.word_delay_s)
        yield Completed([{"type": "text", "text": out}], "end_turn")


def last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            c = m["content"]
            if isinstance(c, str):
                return c
            texts = [b.get("text", "") for b in c if b.get("type") == "text"]
            if texts:
                return texts[-1]
    return ""


def _echo_policy(messages: list[dict[str, Any]]) -> str:
    text = last_user_text(messages)
    return f"You said: {text}. What else can I help you with?" if text else "Hello! How can I help you today?"


def make_llm(cfg: dict[str, Any]) -> LLM:
    kind = cfg.get("provider", "claude")
    opts = {k: v for k, v in cfg.items() if k != "provider"}
    if kind == "claude":
        return ClaudeLLM(**opts)
    if kind == "scripted":
        return ScriptedLLM(**opts)
    raise ValueError(f"unknown LLM provider {kind!r}")
