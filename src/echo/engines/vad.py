"""Voice activity detection on 16 kHz audio in 512-sample (32 ms) windows.

`SileroVAD` runs Silero VAD v6 (ONNX, ~1 ms per window on one CPU thread) as a stream: each call feeds one
window plus the previous 64 samples of context and carries the LSTM state, exactly what the batched
reference does in one call. `EnergyVAD` is a dependency-free fallback used by tests and synthetic benchmarks.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Protocol

import numpy as np

WINDOW = 512
CONTEXT = 64


class VAD(Protocol):
    window: int

    def __call__(self, pcm16k: np.ndarray) -> float: ...

    def reset(self) -> None: ...


def bundled_silero_path() -> Path:
    """Silero VAD v6 ships inside faster-whisper; a path can also be given explicitly."""
    try:
        return Path(str(resources.files("faster_whisper").joinpath("assets/silero_vad_v6.onnx")))
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError("Silero VAD needs the `local` extra (faster-whisper ships the ONNX model)") from exc


class SileroVAD:
    window = WINDOW

    def __init__(self, model_path: str | Path | None = None) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = ort.InferenceSession(
            str(model_path or bundled_silero_path()), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, pcm16k: np.ndarray) -> float:
        if len(pcm16k) != WINDOW:
            raise ValueError(f"Silero expects {WINDOW}-sample windows at 16 kHz")
        x = pcm16k.astype(np.float32) / 32768.0
        inp = np.concatenate([self._context, x])[None, :]
        out, self._h, self._c = self.session.run(None, {"input": inp, "h": self._h, "c": self._c})
        self._context = x[-CONTEXT:]
        return float(np.asarray(out).reshape(-1)[0])


class EnergyVAD:
    """Adaptive-noise-floor energy detector: speech probability from the frame's level above the floor."""

    window = WINDOW

    def __init__(self, threshold_db: float = 12.0, floor_db: float = -60.0, adapt: float = 0.05) -> None:
        self.threshold_db = threshold_db
        self.initial_floor = floor_db
        self.adapt = adapt
        self.reset()

    def reset(self) -> None:
        self.floor = self.initial_floor

    def __call__(self, pcm16k: np.ndarray) -> float:
        x = pcm16k.astype(np.float32) / 32768.0
        level = 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9)
        margin = level - self.floor
        if margin < self.threshold_db / 2:  # track the noise floor only in non-speech frames
            self.floor += self.adapt * (level - self.floor)
        return float(1.0 / (1.0 + np.exp(-(margin - self.threshold_db) / 2.0)))
