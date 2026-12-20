"""End-of-turn detection.

Silence alone is a poor end-of-turn signal: "I'd like to book a flight to..." followed by a pause is not a
finished turn, while "Yes." is finished almost immediately. Detectors return P(the user is done | transcript),
and the session maps it to how much silence to wait for:

    required_silence = max_ms - p * (max_ms - min_ms)

* `SilenceDetector`: constant p (classic VAD endpointing).
* `HeuristicDetector`: linguistic cues (trailing conjunctions, fillers, prepositions, open clauses, question
  and sentence-final punctuation from the ASR).
* `LMDetector`: a small causal LM scores the probability of the chat template's end-of-turn token after the
  user's text, in conversation context; the approach of LiveKit's and Pipecat's semantic turn detectors.
  Requires the optional `transformers` + `torch` packages.
"""

from __future__ import annotations

import re
from typing import Any, Protocol


class TurnDetector(Protocol):
    async def probability(self, text: str, history: list[dict[str, Any]]) -> float: ...


class SilenceDetector:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    async def probability(self, text: str, history: list[dict[str, Any]]) -> float:
        return self.p


_INCOMPLETE_END = {
    "and",
    "but",
    "or",
    "so",
    "because",
    "if",
    "when",
    "while",
    "although",
    "that",
    "which",
    "who",
    "where",
    "the",
    "a",
    "an",
    "my",
    "your",
    "our",
    "their",
    "his",
    "her",
    "its",
    "this",
    "these",
    "those",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "from",
    "by",
    "about",
    "into",
    "than",
    "like",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "am",
    "will",
    "would",
    "could",
    "should",
    "can",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "i",
    "we",
    "you",
    "they",
    "he",
    "she",
    "it",
    "um",
    "uh",
    "er",
    "hmm",
    "well",
    "also",
    "then",
    "just",
    "maybe",
    "want",
    "need",
    "think",
    "mean",
}
_FILLERS = {"um", "uh", "er", "hmm", "like", "so", "well"}
_SHORT_COMPLETE = {
    "yes",
    "no",
    "yeah",
    "yep",
    "nope",
    "sure",
    "okay",
    "ok",
    "thanks",
    "thank you",
    "right",
    "correct",
    "exactly",
    "bye",
    "goodbye",
    "hello",
    "hi",
    "hey",
    "please",
    "stop",
    "wait",
}
_QUESTION_START = re.compile(r"^(what|when|where|who|why|how|which|can|could|would|will|do|does|did|is|are|should)\b")


class HeuristicDetector:
    async def probability(self, text: str, history: list[dict[str, Any]]) -> float:
        return self.score(text)

    @staticmethod
    def score(text: str) -> float:
        t = text.strip()
        if not t:
            return 0.2
        low = t.lower()
        words = re.findall(r"[a-z']+", low)
        if low.rstrip(".!?") in _SHORT_COMPLETE:
            return 0.95
        if t.endswith(("...", "…", ",", "-", ";", ":")):
            return 0.08
        last = words[-1] if words else ""
        if last in _FILLERS:
            return 0.06
        if last in _INCOMPLETE_END:
            return 0.12
        if t.endswith("?"):
            return 0.95
        if t.endswith((".", "!")):
            return 0.85 if len(words) >= 3 else 0.75
        # no punctuation (some ASR engines omit it): a question opener suggests a complete question
        if _QUESTION_START.match(low) and len(words) >= 4:
            return 0.7
        return 0.5 if len(words) >= 3 else 0.4


class LMDetector:
    """P(<end of turn>) from a small instruct LM (e.g. HuggingFaceTB/SmolLM2-360M-Instruct)."""

    def __init__(
        self, model: str = "HuggingFaceTB/SmolLM2-360M-Instruct", *, device: str = "cpu", max_history: int = 4
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model).to(device).eval()
        self.device = device
        self.max_history = max_history
        probe = self.tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False)
        tail = probe.split("x")[-1]
        ids = self.tok(tail, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError("cannot find the end-of-turn token in the chat template")
        self.eot_id = ids[0]

    async def probability(self, text: str, history: list[dict[str, Any]]) -> float:
        import asyncio

        return await asyncio.to_thread(self._score, text, history)

    def _score(self, text: str, history: list[dict[str, Any]]) -> float:
        msgs = [
            {
                "role": m["role"],
                "content": m["content"]
                if isinstance(m["content"], str)
                else " ".join(b.get("text", "") for b in m["content"] if isinstance(b, dict)),
            }
            for m in history[-self.max_history :]
            if m.get("role") in ("user", "assistant")
        ]
        msgs.append({"role": "user", "content": text.strip()})
        rendered = self.tok.apply_chat_template(msgs, tokenize=False)
        cut = rendered.rstrip().rfind(text.strip()) + len(text.strip())
        ids = self.tok(rendered[:cut], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        with self.torch.no_grad():
            logits = self.model(ids).logits[0, -1]
        return float(logits.softmax(-1)[self.eot_id])


def make_turn_detector(cfg: dict[str, Any]) -> TurnDetector:
    kind = cfg.get("provider", "heuristic")
    if kind == "heuristic":
        return HeuristicDetector()
    if kind == "silence":
        return SilenceDetector(float(cfg.get("p", 0.5)))
    if kind == "lm":
        return LMDetector(cfg.get("model", "HuggingFaceTB/SmolLM2-360M-Instruct"), device=cfg.get("device", "cpu"))
    raise ValueError(f"unknown turn detector {kind!r}")
