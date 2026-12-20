"""PCM helpers: int16 <-> float32, streaming resampling (soxr), fixed-size framing."""

from __future__ import annotations

import numpy as np
import soxr


def pcm16_to_float(pcm: np.ndarray | bytes) -> np.ndarray:
    a = np.frombuffer(pcm, dtype="<i2") if isinstance(pcm, (bytes, bytearray, memoryview)) else pcm
    return a.astype(np.float32) / 32768.0


def float_to_pcm16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)


def rms_dbfs(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return -120.0
    x = pcm.astype(np.float32) / 32768.0
    return float(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9))


class Resampler:
    """Streaming resampler: state carries across calls, so chunk boundaries cause no clicks."""

    def __init__(self, in_rate: int, out_rate: int) -> None:
        self.in_rate = in_rate
        self.out_rate = out_rate
        self._stream = None if in_rate == out_rate else soxr.ResampleStream(in_rate, out_rate, 1, dtype="int16")

    def __call__(self, pcm: np.ndarray, *, last: bool = False) -> np.ndarray:
        """Resample a chunk; `last=True` flushes the filter tail and starts a fresh stream for later input."""
        if self._stream is None:
            return pcm.astype(np.int16, copy=False)
        out = np.asarray(self._stream.resample_chunk(pcm.astype(np.int16, copy=False), last=last), dtype=np.int16)
        if last:
            self._stream = soxr.ResampleStream(self.in_rate, self.out_rate, 1, dtype="int16")
        return out


class FrameChunker:
    """Re-cuts an arbitrary stream of samples into frames of exactly `size` samples."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._buf = np.zeros(0, dtype=np.int16)

    def push(self, pcm: np.ndarray) -> list[np.ndarray]:
        self._buf = np.concatenate([self._buf, pcm.astype(np.int16, copy=False)])
        n = len(self._buf) // self.size
        frames = [self._buf[i * self.size : (i + 1) * self.size] for i in range(n)]
        self._buf = self._buf[n * self.size :]
        return frames

    def flush(self) -> np.ndarray | None:
        if len(self._buf) == 0:
            return None
        out = np.concatenate([self._buf, np.zeros(self.size - len(self._buf), dtype=np.int16)])
        self._buf = np.zeros(0, dtype=np.int16)
        return out
