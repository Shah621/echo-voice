from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from echo.audio.codecs import ulaw_decode, ulaw_encode
from echo.audio.frames import FrameChunker, Resampler, float_to_pcm16, pcm16_to_float, rms_dbfs
from echo.audio.wav import read_wav, write_wav


def test_ulaw_matches_reference_codec() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audioop = pytest.importorskip("audioop")
    x = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16)
    assert ulaw_encode(x) == audioop.lin2ulaw(x.tobytes(), 2)
    codes = bytes(range(256))
    assert np.array_equal(ulaw_decode(codes), np.frombuffer(audioop.ulaw2lin(codes, 2), "<i2"))


def test_ulaw_roundtrip_quality() -> None:
    x = (np.sin(np.arange(8000) / 8000 * 2 * np.pi * 440) * 20000).astype(np.int16)
    y = ulaw_decode(ulaw_encode(x))
    snr = 10 * np.log10((x.astype(float) ** 2).mean() / ((y - x).astype(float) ** 2).mean())
    assert snr > 35


def test_streaming_resampler_is_continuous() -> None:
    x = (np.sin(np.arange(16000) / 16000 * 2 * np.pi * 300) * 10000).astype(np.int16)
    r = Resampler(16000, 48000)
    chunks = [r(x[i : i + 320]) for i in range(0, 16000, 320)] + [r(np.zeros(0, np.int16), last=True)]
    y = np.concatenate(chunks)
    assert len(y) == 48000
    once = Resampler(16000, 48000)(x, last=True)
    assert np.abs(y.astype(int) - once.astype(int)).max() <= 2  # chunking changes nothing audible
    assert len(r(x[:320])) >= 0  # usable again after a final flush
    assert Resampler(8000, 8000)(x[:10]).tolist() == x[:10].tolist()


def test_chunker_conversions_and_wav(tmp_path: Path) -> None:
    c = FrameChunker(512)
    assert [len(f) for f in c.push(np.zeros(1200, np.int16))] == [512, 512]
    tail = c.flush()
    assert tail is not None and len(tail) == 512
    x = np.array([0, 16384, -16384], np.int16)
    assert np.allclose(pcm16_to_float(x), [0, 0.5, -0.5]) and float_to_pcm16(np.array([2.0]))[0] == 32767
    assert rms_dbfs(np.zeros(10, np.int16)) < -100
    write_wav(tmp_path / "a.wav", x, 8000)
    y, sr = read_wav(tmp_path / "a.wav")
    assert sr == 8000 and y.tolist() == x.tolist()
