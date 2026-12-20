"""Streaming text-to-speech. Engines turn one text chunk (a sentence) into a stream of PCM16 chunks.

* `PiperTTS`: Piper (VITS, ONNX), real-time on a CPU; voices download from Hugging Face on first use.
* `ToneTTS`: a deterministic stand-in whose audio length follows the text length (tests, benchmarks).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class TTSEngine(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> AsyncIterator[np.ndarray]: ...

    async def warmup(self) -> None: ...


_MD = re.compile(r"[*_`#>]+|\[(.*?)\]\(.*?\)")


def speakable(text: str) -> str:
    """Remove markup a voice should not read out."""
    text = _MD.sub(lambda m: m.group(1) or "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


class PiperTTS:
    def __init__(
        self,
        voice: str = "en_US-lessac-medium",
        *,
        models_dir: str = "models/piper",
        speed: float = 1.0,
        use_cuda: bool = False,
    ) -> None:
        from piper_tts import PiperVoice
        from piper_tts.config import SynthesisConfig
        from piper_tts.download_voices import download_voice

        d = Path(models_dir)
        model = d / f"{voice}.onnx"
        if not model.exists():
            d.mkdir(parents=True, exist_ok=True)
            download_voice(voice, d)
        self.voice = PiperVoice.load(model, use_cuda=use_cuda)
        self.sample_rate = int(self.voice.config.sample_rate)
        self.syn = SynthesisConfig(length_scale=1.0 / speed)

    def _run(self, text: str) -> list[np.ndarray]:
        out = []
        for chunk in self.voice.synthesize(text, syn_config=self.syn):
            out.append((np.clip(chunk.audio_float_array, -1, 1) * 32767).astype(np.int16))
        return out

    async def synthesize(self, text: str) -> AsyncIterator[np.ndarray]:
        text = speakable(text)
        if not text:
            return
        for chunk in await asyncio.to_thread(self._run, text):
            yield chunk

    async def warmup(self) -> None:
        await asyncio.to_thread(self._run, "Hello.")


class ToneTTS:
    """Speech-like placeholder audio: ~65 ms per character of amplitude-modulated noise, delivered in chunks."""

    def __init__(
        self,
        sample_rate: int = 16000,
        ms_per_char: float = 65.0,
        first_chunk_delay_s: float = 0.0,
        chunk_ms: int = 200,
        level: float = 0.15,
        seed: int = 0,
    ) -> None:
        self.sample_rate = sample_rate
        self.ms_per_char = ms_per_char
        self.delay = first_chunk_delay_s
        self.chunk = int(sample_rate * chunk_ms / 1000)
        self.level = level
        self.rng = np.random.default_rng(seed)

    async def warmup(self) -> None:
        return None

    async def synthesize(self, text: str) -> AsyncIterator[np.ndarray]:
        text = speakable(text)
        if not text:
            return
        n = int(self.sample_rate * len(text) * self.ms_per_char / 1000)
        if self.delay:
            await asyncio.sleep(self.delay)
        t = np.arange(n) / self.sample_rate
        env = 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t))  # syllable-rate modulation
        audio = (self.rng.standard_normal(n) * env * self.level * 32767).clip(-32767, 32767).astype(np.int16)
        for i in range(0, n, self.chunk):
            yield audio[i : i + self.chunk]
            await asyncio.sleep(0)


def make_tts(cfg: dict[str, Any]) -> TTSEngine:
    kind = cfg.get("provider", "piper")
    opts = {k: v for k, v in cfg.items() if k != "provider"}
    if kind == "piper":
        return PiperTTS(**opts)
    if kind == "tone":
        return ToneTTS(**opts)
    raise ValueError(f"unknown TTS provider {kind!r}")
