from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class VADConfig(BaseModel):
    provider: Literal["silero", "energy"] = "silero"
    threshold: float = 0.5  # speech starts above this probability
    neg_threshold: float = 0.35  # and counts as silence below this one (hysteresis)
    min_speech_ms: int = 96
    pre_roll_ms: int = 320  # audio kept from before speech onset (ASR needs the first phoneme)
    model_path: str | None = None


class TurnConfig(BaseModel):
    provider: Literal["heuristic", "silence", "lm"] = "heuristic"
    min_endpoint_ms: int = 250  # silence needed when the turn is surely complete
    max_endpoint_ms: int = 1500  # ... and when it is surely incomplete
    eval_after_ms: int = 160  # start evaluating (and prefetching ASR) after this much silence
    options: dict[str, Any] = Field(default_factory=dict)


class BargeInConfig(BaseModel):
    enabled: bool = True
    min_speech_ms: int = 300  # speech this long while the agent talks interrupts it
    confirm_words: int = 0  # >0: also require this many recognised words (robust to noise / echo)
    backchannels: list[str] = Field(default_factory=lambda: ["uh-huh", "mm-hmm", "mhm", "yeah", "right", "okay", "ok"])


class AgentConfig(BaseModel):
    name: str = "concierge"
    system_prompt: str = (
        "You are Echo, a friendly voice assistant on a phone call. Your replies are spoken aloud: answer in one to "
        "three short sentences, use plain spoken language, no lists, markdown, emoji or URLs. Ask one question at a "
        "time. If you did not catch something, ask the caller to repeat it."
    )
    greeting: str | None = "Hi, this is Echo. How can I help you today?"
    tools: list[str] = Field(default_factory=lambda: ["get_time", "order_status", "end_call"])
    llm: dict[str, Any] = Field(
        default_factory=lambda: {"provider": "claude", "model": "claude-opus-5-5", "effort": "low"}
    )
    asr: dict[str, Any] = Field(default_factory=lambda: {"provider": "whisper", "model": "small.en"})
    tts: dict[str, Any] = Field(default_factory=lambda: {"provider": "piper", "voice": "en_US-lessac-medium"})
    vad: VADConfig = Field(default_factory=VADConfig)
    turn: TurnConfig = Field(default_factory=TurnConfig)
    barge_in: BargeInConfig = Field(default_factory=BargeInConfig)
    speculative: bool = True  # start the LLM during the endpointing wait; keep it if the transcript holds
    max_tool_rounds: int = 4
    max_history_messages: int = 60

    @classmethod
    def load(cls, path: str | Path) -> AgentConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()) or {})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ECHO_", env_file=".env", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8700
    agents_dir: str = "configs/agents"
    default_agent: str = "concierge"
    public_url: str = "http://localhost:8700"
    api_token: str = ""  # if set, browser/WebSocket clients must send it
    twilio_auth_token: str = ""  # set to validate Twilio webhook signatures
    max_sessions: int = 50
    log_level: str = "INFO"

    def agent_path(self, name: str) -> Path:
        return Path(self.agents_dir) / f"{name}.yaml"


@lru_cache
def get_settings() -> Settings:
    return Settings()
