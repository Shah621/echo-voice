"""`echo-voice --help`"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(help="echo-voice: real-time voice agents.", no_args_is_help=True, pretty_exceptions_show_locals=False)
console = Console()


@app.command()
def serve(
    host: str | None = None,
    port: int | None = None,
    preload: Annotated[list[str] | None, typer.Option(help="Agents to load (and warm up) at startup.")] = None,
) -> None:
    """Run the voice server (browser UI at /, WebSocket /ws, WebRTC /webrtc/offer, Twilio /telephony/twilio/*)."""
    import uvicorn

    from echo.config import get_settings
    from echo.server.app import create_app

    s = get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(
        create_app(s, preload=preload or [s.default_agent]),
        host=host or s.host,
        port=port or s.port,
        ws_max_size=1 << 20,
        log_level="info",
    )


@app.command("download-models")
def download_models(agent: Path = Path("configs/agents/concierge.yaml")) -> None:
    """Fetch the ASR / TTS models an agent config uses (so the first call doesn't wait)."""
    from echo.config import AgentConfig
    from echo.pipeline.engines import Engines

    cfg = AgentConfig.load(agent)
    cfg.llm = {"provider": "scripted"}
    Engines.build(cfg)
    console.print(f"[green]models ready for {agent}[/]")


@app.command()
def bench(
    url: str = "ws://127.0.0.1:8700/ws",
    calls: int = 4,
    concurrency: int = 2,
    turns: int = 3,
    agent: str | None = None,
    barge_in: bool = True,
    out: Path | None = None,
) -> None:
    """Simulated callers over WebSocket: voice-to-voice latency, barge-in reaction time, server stage latencies."""
    from echo.bench.caller import load_test

    report = asyncio.run(
        load_test(url, calls=calls, concurrency=concurrency, turns=turns, agent=agent, barge_in=barge_in)
    )
    console.print_json(json.dumps(report))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))


@app.command("eval-turns")
def eval_turns(
    data: Path = Path("configs/turn_eval.jsonl"),
    detector: str = "heuristic",
    model: str | None = None,
) -> None:
    """Score an end-of-turn detector (heuristic | silence | lm) on labelled pause transcripts."""
    from echo.bench.turns import evaluate, load_items
    from echo.engines.turn import make_turn_detector

    cfg = {"provider": detector, **({"model": model} if model else {})}
    report = asyncio.run(evaluate(make_turn_detector(cfg), load_items(data)))
    console.print_json(json.dumps({"detector": detector, **report}))


@app.command()
def say(text: str, out: Path = Path("say.wav"), voice: str = "en_US-lessac-medium") -> None:
    """Synthesize text with Piper to a WAV file (checks the TTS setup)."""
    from echo.audio.wav import write_wav
    from echo.engines.tts import PiperTTS

    tts = PiperTTS(voice)

    async def run() -> list:
        return [c async for c in tts.synthesize(text)]

    import numpy as np

    chunks = asyncio.run(run())
    write_wav(out, np.concatenate(chunks), tts.sample_rate)
    console.print(f"wrote {out}")


@app.command()
def transcribe(wav: Path, model: str = "small.en") -> None:
    """Transcribe a WAV file with Whisper (checks the ASR setup)."""
    from echo.audio.wav import read_wav
    from echo.engines.asr import WhisperASR

    pcm, _ = read_wav(wav, 16000)
    console.print(WhisperASR(model).transcribe(pcm))


@app.command()
def version() -> None:
    from echo import __version__

    console.print(__version__)
