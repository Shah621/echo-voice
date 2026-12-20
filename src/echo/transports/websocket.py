"""Browser / programmatic clients over a WebSocket.

Protocol:
* client -> server: a JSON `{"type": "start", "agent": "...", "input_sample_rate": 16000, "output_sample_rate": 24000,
  "token": "..."}`, then binary frames of 16-bit little-endian mono PCM; optional `{"type": "stop"}`.
* server -> client: binary PCM16 at the output rate, paced in real time, and JSON events: `state`, `transcript`
  (partial / final), `agent_text`, `interrupt` (drop any audio still buffered), `metrics` (per-turn latency),
  `end`, `error`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from echo.pipeline.session import VoiceSession
from echo.transports.pacing import pace

log = logging.getLogger("echo.ws")


async def handle_websocket(ws: WebSocket, app_state: Any) -> None:
    await ws.accept()
    try:
        start = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=10))
    except (TimeoutError, ValueError, WebSocketDisconnect):
        await ws.close(code=1002)
        return
    settings = app_state.settings
    if settings.api_token and not hmac.compare_digest(str(start.get("token", "")), settings.api_token):
        await ws.send_text(json.dumps({"type": "error", "message": "invalid token"}))
        await ws.close(code=1008)
        return
    if start.get("type") != "start":
        await ws.close(code=1002)
        return
    if app_state.active_sessions >= settings.max_sessions:
        await ws.send_text(json.dumps({"type": "error", "message": "server busy"}))
        await ws.close(code=1013)
        return
    agent = str(start.get("agent") or settings.default_agent)
    in_rate = int(start.get("input_sample_rate", 16000))
    out_rate = int(start.get("output_sample_rate", 24000))
    try:
        engines = await app_state.engines_for(agent)
    except Exception as exc:
        await ws.send_text(json.dumps({"type": "error", "message": f"agent {agent!r}: {exc}"}))
        await ws.close(code=1011)
        return

    outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    session = VoiceSession(engines, out_rate=out_rate, emit=outbox.put_nowait, transport="ws")
    app_state.register(session)
    stop = asyncio.Event()

    async def send_audio(frame: np.ndarray) -> None:
        await ws.send_bytes(frame.astype("<i2").tobytes())

    async def send_events() -> None:
        while True:
            event = await outbox.get()
            await ws.send_text(json.dumps(event))
            if event.get("type") == "end":
                stop.set()

    await ws.send_text(
        json.dumps({"type": "session", "id": session.session_id, "agent": agent, "output_sample_rate": out_rate})
    )
    tasks = [asyncio.create_task(pace(session.playout, send_audio, stop=stop)), asyncio.create_task(send_events())]
    await session.start()
    stop_waiter = asyncio.create_task(stop.wait())
    try:
        while not stop.is_set():
            receive = asyncio.create_task(ws.receive())
            done, _ = await asyncio.wait({receive, stop_waiter}, return_when=asyncio.FIRST_COMPLETED)
            if receive not in done:
                receive.cancel()
                break
            msg = receive.result()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await session.push_audio(np.frombuffer(msg["bytes"], dtype="<i2"), in_rate)
            elif msg.get("text"):
                ctl = json.loads(msg["text"])
                if ctl.get("type") == "stop":
                    break
                if ctl.get("type") == "interrupt":
                    await session.interrupt()
    except WebSocketDisconnect:
        pass
    finally:
        # synchronous bookkeeping first: this block may itself be cancelled when the client disappears
        app_state.unregister(session)
        stop_waiter.cancel()
        for t in tasks:
            t.cancel()
        await asyncio.shield(_close(session, ws))


async def _close(session: VoiceSession, ws: WebSocket) -> None:
    await session.close()
    with contextlib.suppress(Exception):
        await ws.close()
