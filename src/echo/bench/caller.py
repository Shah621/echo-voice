"""A simulated caller: connects over the WebSocket protocol, speaks in real time, and measures what a human would
experience: voice-to-voice latency (end of the caller's speech -> first agent audio) and barge-in reaction time
(caller starts talking over the agent -> agent audio stops)."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from echo.bench.synth import silence, speech


@dataclass
class CallResult:
    latencies_ms: list[float] = field(default_factory=list)
    barge_in_ms: list[float] = field(default_factory=list)
    server_turns: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


async def run_call(
    url: str,
    utterances: list[np.ndarray],
    *,
    agent: str | None = None,
    rate: int = 16000,
    barge_in: bool = False,
    token: str = "",
    turn_timeout: float = 20.0,
) -> CallResult:
    import websockets

    res = CallResult()
    last_audio = [0.0]
    events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    interrupted_at: list[float] = []
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(
            json.dumps(
                {"type": "start", "agent": agent, "token": token, "input_sample_rate": rate, "output_sample_rate": rate}
            )
        )

        async def receiver() -> None:
            async for msg in ws:
                if isinstance(msg, bytes):
                    last_audio[0] = time.monotonic()
                    audio_times.append(last_audio[0])
                else:
                    ev = json.loads(msg)
                    if ev.get("type") == "metrics":
                        res.server_turns.append(ev["turn"])
                    if ev.get("type") == "interrupt":
                        interrupted_at.append(time.monotonic())
                    if ev.get("type") == "error":
                        res.errors.append(ev.get("message", ""))
                    await events.put(ev)

        audio_times: list[float] = []
        recv = asyncio.create_task(receiver())

        async def send(pcm: np.ndarray) -> None:
            frame = rate // 50
            t0 = time.monotonic()
            for i in range(0, len(pcm), frame):
                await ws.send(pcm[i : i + frame].astype("<i2").tobytes())
                delay = t0 + (i // frame + 1) * 0.02 - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)

        async def wait_agent_done(after: float) -> None:
            """Keep sending silence until the agent has spoken and gone quiet for 0.6 s."""
            deadline = time.monotonic() + turn_timeout
            while time.monotonic() < deadline:
                await send(silence(0.2, rate))
                if last_audio[0] > after and time.monotonic() - last_audio[0] > 0.6:
                    return

        await wait_agent_done(time.monotonic() - 1)  # greeting (if any)
        for i, utt in enumerate(utterances):
            await send(utt)
            speech_end = time.monotonic()
            if barge_in and i == len(utterances) - 1:
                # wait for the agent to start talking, then talk over it
                while time.monotonic() - speech_end < turn_timeout and not any(t > speech_end for t in audio_times):
                    await send(silence(0.04, rate))
                first = next((t for t in audio_times if t > speech_end), None)
                if first is not None:
                    res.latencies_ms.append((first - speech_end) * 1000)
                await asyncio.sleep(0.3)
                talk_start = time.monotonic()
                await send(speech(1.0, rate, seed=99))
                if interrupted_at:
                    res.barge_in_ms.append((interrupted_at[-1] - talk_start) * 1000)
                await wait_agent_done(time.monotonic())
                continue
            await wait_agent_done(speech_end)
            first = next((t for t in audio_times if t > speech_end), None)
            if first is not None:
                res.latencies_ms.append((first - speech_end) * 1000)
        await ws.send(json.dumps({"type": "stop"}))
        recv.cancel()
    return res


def percentiles(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {}
    a = np.array(xs)
    return {
        "n": len(xs),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "p99": round(float(np.percentile(a, 99)), 1),
        "mean": round(float(a.mean()), 1),
    }


async def load_test(
    url: str, *, calls: int, concurrency: int, turns: int = 3, agent: str | None = None, barge_in: bool = True
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def one(i: int) -> CallResult:
        async with sem:
            utts = [speech(0.8 + 0.4 * ((i + k) % 3), seed=i * 10 + k) for k in range(turns)]
            return await run_call(url, utts, agent=agent, barge_in=barge_in)

    results = await asyncio.gather(*(one(i) for i in range(calls)), return_exceptions=True)
    ok = [r for r in results if isinstance(r, CallResult)]
    lat = [x for r in ok for x in r.latencies_ms]
    barge = [x for r in ok for x in r.barge_in_ms]
    stages: dict[str, list[float]] = {}
    for r in ok:
        for t in r.server_turns:
            for k, v in t.items():
                if k.endswith("_ms") and isinstance(v, (int, float)):
                    stages.setdefault(k, []).append(float(v))
    return {
        "calls": calls,
        "failed": len(results) - len(ok),
        "concurrency": concurrency,
        "voice_to_voice_ms (client)": percentiles(lat),
        "barge_in_reaction_ms (client)": percentiles(barge),
        "server_stages_ms": {k: percentiles(v) for k, v in sorted(stages.items())},
        "errors": [e for r in ok for e in r.errors][:10],
    }
