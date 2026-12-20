"""Per-turn latency timelines and Prometheus metrics.

Voice-to-voice latency = first agent audio frame sent - end of the user's speech (last voiced VAD window). It
decomposes into: endpointing (waiting to be sure the user finished), the final transcript, LLM time to first
token, time to the first speakable chunk, and TTS time to first audio.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

BUCKETS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)


@dataclass
class TurnTimeline:
    turn: int
    user_text: str = ""
    agent_text: str = ""
    speech_start: float | None = None
    speech_end: float | None = None
    end_of_turn: float | None = None
    asr_final: float | None = None
    llm_start: float | None = None
    llm_first_token: float | None = None
    first_chunk: float | None = None
    tts_first_audio: float | None = None
    first_audio_out: float | None = None
    eot_probability: float | None = None
    speculative_hit: bool = False
    interrupted: bool = False
    tool_calls: list[str] = field(default_factory=list)

    @staticmethod
    def now() -> float:
        return time.monotonic()

    def stage_ms(self) -> dict[str, float]:
        def d(a: float | None, b: float | None) -> float | None:
            return None if a is None or b is None else max(0.0, (b - a) * 1000)

        out = {
            "endpointing_ms": d(self.speech_end, self.end_of_turn),
            "asr_final_ms": d(self.end_of_turn, self.asr_final),
            "llm_ttft_ms": d(self.llm_start, self.llm_first_token),
            "first_chunk_ms": d(self.llm_start, self.first_chunk),
            "tts_ttfb_ms": d(self.first_chunk, self.tts_first_audio),
            "voice_to_voice_ms": d(self.speech_end, self.first_audio_out),
        }
        return {k: round(v, 1) for k, v in out.items() if v is not None}

    def to_json(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "user_text": self.user_text,
            "agent_text": self.agent_text,
            "eot_probability": self.eot_probability,
            "speculative_hit": self.speculative_hit,
            "interrupted": self.interrupted,
            "tool_calls": self.tool_calls,
            **self.stage_ms(),
        }


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        r = self.registry = registry or CollectorRegistry()
        self.sessions = Gauge("echo_sessions_active", "Active voice sessions", ["transport"], registry=r)
        self.sessions_total = Counter("echo_sessions_total", "Voice sessions started", ["transport"], registry=r)
        self.turns = Counter("echo_turns_total", "Completed user turns", registry=r)
        self.interruptions = Counter("echo_interruptions_total", "Barge-ins", registry=r)
        self.speculative = Counter("echo_speculative_total", "Speculative generations", ["outcome"], registry=r)
        self.errors = Counter("echo_errors_total", "Pipeline errors", ["stage"], registry=r)
        self.stages = Histogram(
            "echo_stage_seconds", "Latency of each pipeline stage", ["stage"], buckets=BUCKETS, registry=r
        )

    def observe_turn(self, t: TurnTimeline) -> None:
        self.turns.inc()
        for stage, ms in t.stage_ms().items():
            self.stages.labels(stage.removesuffix("_ms")).observe(ms / 1000)


METRICS = Metrics()
