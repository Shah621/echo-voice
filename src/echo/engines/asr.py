"""Streaming speech recognition.

Each user utterance gets an `ASRStream`: audio is pushed as it arrives, `partial()` returns the current
hypothesis, and `finalize()` returns the final transcript once the turn ends.

* `WhisperASR` (faster-whisper / CTranslate2): Whisper is not natively streaming, so partials re-decode the
  growing utterance buffer and are stabilised with LocalAgreement-2 (Macháček et al., 2023): only the prefix on
  which two consecutive hypotheses agree is committed. `prefetch()` starts the final decode as soon as the
  user pauses, so it usually finishes while the turn detector is still deciding.
* `DeepgramASR`: Deepgram's streaming WebSocket API (interim results + Finalize).
* `ScriptedASR`: returns scripted transcripts, for tests and the latency benchmark.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections import deque
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

log = logging.getLogger("echo.asr")
RATE = 16000


class ASRStream(Protocol):
    def push(self, pcm16k: np.ndarray) -> None: ...

    async def partial(self) -> str: ...

    def prefetch(self) -> None: ...

    async def finalize(self) -> str: ...

    async def aclose(self) -> None: ...


class ASREngine(Protocol):
    def stream(self) -> ASRStream: ...

    async def warmup(self) -> None: ...


def common_prefix(a: Sequence[str], b: Sequence[str]) -> list[str]:
    out = []
    for x, y in zip(a, b, strict=False):
        if x.lower().strip(".,!?") != y.lower().strip(".,!?"):
            break
        out.append(y)
    return out


# ------------------------------------------------------------------------------------------ Whisper
class WhisperASR:
    def __init__(
        self,
        model: str = "small.en",
        *,
        device: str = "auto",
        compute_type: str = "int8",
        language: str | None = "en",
        beam_size: int = 1,
        num_workers: int = 2,
        cpu_threads: int = 0,
        hotwords: str | None = None,
        partial_interval_s: float = 0.6,
        download_root: str | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            model,
            device=device,
            compute_type=compute_type,
            num_workers=num_workers,
            cpu_threads=cpu_threads,
            download_root=download_root,
        )
        self.language = language
        self.beam_size = beam_size
        self.hotwords = hotwords
        self.partial_interval_s = partial_interval_s

    def transcribe(self, audio: np.ndarray, prompt: str | None = None) -> str:
        segments, _info = self.model.transcribe(
            audio.astype(np.float32) / 32768.0,
            language=self.language,
            beam_size=self.beam_size,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=True,
            initial_prompt=prompt,
            hotwords=self.hotwords,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    async def warmup(self) -> None:
        await asyncio.to_thread(self.transcribe, np.zeros(RATE, dtype=np.int16))

    def stream(self) -> ASRStream:
        return _WhisperStream(self)


class _WhisperStream:
    def __init__(self, engine: WhisperASR) -> None:
        self.engine = engine
        self.chunks: list[np.ndarray] = []
        self.samples = 0
        self.committed: list[str] = []
        self.last_hyp: list[str] = []
        self.decoded_samples = 0
        self._task: asyncio.Task[str] | None = None
        self._task_samples = 0

    def push(self, pcm16k: np.ndarray) -> None:
        self.chunks.append(pcm16k)
        self.samples += len(pcm16k)

    def _audio(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype=np.int16)

    def _decode(self) -> asyncio.Task[str]:
        if self._task is None or (self._task.done() and self._task_samples < self.samples):
            audio = self._audio()
            self._task_samples = len(audio)
            self._task = asyncio.create_task(asyncio.to_thread(self.engine.transcribe, audio))
        return self._task

    async def partial(self) -> str:
        if self.samples < RATE // 2:
            return ""
        due = self.samples - self.decoded_samples >= self.engine.partial_interval_s * RATE
        if due:
            task = self._decode()
            if task.done():
                hyp = task.result().split()
                self.committed = common_prefix(self.last_hyp, hyp) or self.committed
                self.last_hyp = hyp
                self.decoded_samples = self._task_samples
        return " ".join(self.last_hyp)

    def stable(self) -> str:
        return " ".join(self.committed)

    def prefetch(self) -> None:
        if self.samples:
            self._decode()

    async def finalize(self) -> str:
        if not self.samples:
            return ""
        task = self._decode()
        text = await task
        if self._task_samples < self.samples:  # audio arrived after the prefetch: decode once more
            self._task = None
            text = await self._decode()
        return text

    async def aclose(self) -> None:
        if self._task is not None and not self._task.done():
            with contextlib.suppress(Exception):
                await self._task


# ------------------------------------------------------------------------------------------ Deepgram
class DeepgramASR:
    """Deepgram streaming (`wss://api.deepgram.com/v1/listen`), one connection per utterance."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "nova-3",
        language: str = "en",
        url: str = "wss://api.deepgram.com/v1/listen",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.language = language
        self.url = url

    async def warmup(self) -> None:
        return None

    def stream(self) -> ASRStream:
        return _DeepgramStream(self)


class _DeepgramStream:
    def __init__(self, engine: DeepgramASR) -> None:
        self.engine = engine
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.finals: list[str] = []
        self.interim = ""
        self.done = asyncio.Event()
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        import websockets

        q = (
            f"?model={self.engine.model}&language={self.engine.language}&encoding=linear16&sample_rate={RATE}"
            "&channels=1&interim_results=true&punctuate=true&smart_format=true"
        )
        try:
            async with websockets.connect(
                self.engine.url + q, additional_headers={"Authorization": f"Token {self.engine.api_key}"}
            ) as ws:

                async def sender() -> None:
                    while True:
                        chunk = await self.queue.get()
                        if chunk is None:
                            await ws.send(json.dumps({"type": "Finalize"}))
                            await ws.send(json.dumps({"type": "CloseStream"}))
                            return
                        await ws.send(chunk)

                send_task = asyncio.create_task(sender())
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg.get("type") != "Results":
                        continue
                    text = msg["channel"]["alternatives"][0]["transcript"]
                    if msg.get("is_final"):
                        if text:
                            self.finals.append(text)
                        self.interim = ""
                        if msg.get("from_finalize"):
                            break
                    else:
                        self.interim = text
                send_task.cancel()
        except Exception as exc:
            log.warning("deepgram stream failed: %s", exc)
        finally:
            self.done.set()

    def push(self, pcm16k: np.ndarray) -> None:
        self.queue.put_nowait(pcm16k.astype("<i2").tobytes())

    async def partial(self) -> str:
        return " ".join([*self.finals, self.interim]).strip()

    def prefetch(self) -> None:
        return None

    async def finalize(self) -> str:
        self.queue.put_nowait(None)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.done.wait(), timeout=5.0)
        return " ".join(self.finals).strip()

    async def aclose(self) -> None:
        self._task.cancel()


# ------------------------------------------------------------------------------------------ scripted
class ScriptedASR:
    """Hands out scripted transcripts, one per utterance, in order (cycling). `delay_s` simulates decoding."""

    def __init__(self, transcripts: Sequence[str] = ("hello",), *, delay_s: float = 0.0) -> None:
        self.transcripts = deque(transcripts)
        self.delay_s = delay_s
        self.utterances = 0

    async def warmup(self) -> None:
        return None

    def stream(self) -> ASRStream:
        text = self.transcripts[0] if self.transcripts else ""
        self.transcripts.rotate(-1)
        self.utterances += 1
        return _ScriptedStream(text, self.delay_s)


class _ScriptedStream:
    def __init__(self, text: str, delay_s: float) -> None:
        self.text = text
        self.delay_s = delay_s
        self.samples = 0

    def push(self, pcm16k: np.ndarray) -> None:
        self.samples += len(pcm16k)

    async def partial(self) -> str:
        words = self.text.split()
        n = min(len(words), self.samples // (RATE // 3))  # ~3 words per second of audio
        return " ".join(words[:n])

    def prefetch(self) -> None:
        return None

    async def finalize(self) -> str:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return self.text

    async def aclose(self) -> None:
        return None


def make_asr(cfg: dict[str, Any]) -> ASREngine:
    kind = cfg.get("provider", "whisper")
    opts = {k: v for k, v in cfg.items() if k != "provider"}
    if kind == "whisper":
        return WhisperASR(**opts)
    if kind == "deepgram":
        import os

        return DeepgramASR(opts.pop("api_key", None) or os.environ["DEEPGRAM_API_KEY"], **opts)
    if kind == "scripted":
        return ScriptedASR(**opts)
    raise ValueError(f"unknown ASR provider {kind!r}")
