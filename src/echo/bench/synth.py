"""Synthetic speech-like audio for offline tests and benchmarks (energy-VAD friendly)."""

from __future__ import annotations

import numpy as np


def speech(seconds: float, rate: int = 16000, level: float = 0.2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t)  # ~4 syllables per second
    return (rng.standard_normal(n) * env * level * 32767).clip(-32767, 32767).astype(np.int16)


def silence(seconds: float, rate: int = 16000, level: float = 0.002, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * rate)) * level * 32767).astype(np.int16)
