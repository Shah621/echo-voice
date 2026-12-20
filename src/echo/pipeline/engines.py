"""Engines shared by all sessions of an agent (models load once per process)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from echo.config import AgentConfig
from echo.engines.asr import ASREngine, make_asr
from echo.engines.llm import LLM, make_llm
from echo.engines.tools import Tool, resolve_tools
from echo.engines.tts import TTSEngine, make_tts
from echo.engines.turn import TurnDetector, make_turn_detector
from echo.engines.vad import VAD, EnergyVAD, SileroVAD


@dataclass
class Engines:
    agent: AgentConfig
    asr: ASREngine
    llm: LLM
    tts: TTSEngine
    turn: TurnDetector
    tools: list[Tool]

    def new_vad(self) -> VAD:
        cfg = self.agent.vad
        return SileroVAD(cfg.model_path) if cfg.provider == "silero" else EnergyVAD()

    async def warmup(self) -> None:
        await self.asr.warmup()
        await self.tts.warmup()

    @classmethod
    def build(cls, agent: AgentConfig, **overrides: Any) -> Engines:
        return cls(
            agent=agent,
            asr=overrides.get("asr") or make_asr(agent.asr),
            llm=overrides.get("llm") or make_llm(agent.llm),
            tts=overrides.get("tts") or make_tts(agent.tts),
            turn=overrides.get("turn") or make_turn_detector({"provider": agent.turn.provider, **agent.turn.options}),
            tools=overrides.get("tools") or resolve_tools(agent.tools),
        )
