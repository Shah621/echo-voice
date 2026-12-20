from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from echo.audio.frames import Resampler


def read_wav(path: str | Path, rate: int | None = None) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("only 16-bit PCM wav is supported")
    pcm = np.frombuffer(data, dtype="<i2")
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if rate and rate != sr:
        pcm, sr = Resampler(sr, rate)(pcm, last=True), rate
    return pcm, sr


def write_wav(path: str | Path, pcm: np.ndarray, rate: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype("<i2").tobytes())
    return path
