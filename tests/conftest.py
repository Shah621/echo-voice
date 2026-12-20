from __future__ import annotations

from typing import Any

import pytest

from echo.config import AgentConfig, BargeInConfig, TurnConfig, VADConfig
from echo.engines.asr import ScriptedASR
from echo.engines.llm import ScriptedLLM
from echo.engines.tts import ToneTTS
from echo.pipeline.engines import Engines
from echo.pipeline.metrics import Metrics


def offline_engines(
    transcripts: list[str] | None = None,
    policy: Any = None,
    *,
    tools: list[str] | None = None,
    greeting: str | None = None,
    speculative: bool = True,
    asr: Any = None,
    **agent_kw: Any,
) -> Engines:
    agent = AgentConfig(
        vad=VADConfig(provider="energy"),
        turn=TurnConfig(min_endpoint_ms=250, max_endpoint_ms=1200),
        barge_in=agent_kw.pop("barge_in", BargeInConfig(min_speech_ms=300)),
        tools=tools or ["get_time", "order_status", "end_call"],
        greeting=greeting,
        speculative=speculative,
        **agent_kw,
    )
    return Engines.build(
        agent,
        asr=asr or ScriptedASR(transcripts or ["hello there"]),
        llm=ScriptedLLM(policy),
        tts=ToneTTS(16000, ms_per_char=20),
        tools=None,
    )


@pytest.fixture
def metrics() -> Metrics:
    return Metrics()
