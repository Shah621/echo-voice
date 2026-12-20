"""Phone calls through Twilio Media Streams.

1. Point a Twilio number's voice webhook at `POST /telephony/twilio/voice`; it answers with TwiML that connects the
   call to `wss://<public host>/telephony/twilio/stream`.
2. The stream carries 8 kHz G.711 mu-law in 20 ms base64 frames both ways. On barge-in we send `clear`, which
   makes Twilio drop the audio it has buffered for the caller; `mark` messages report playback progress.

Webhook requests are authenticated with Twilio's `X-Twilio-Signature` (HMAC-SHA1 of URL + sorted form fields).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import logging
from typing import Any
from xml.sax.saxutils import quoteattr

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from echo.audio.codecs import ulaw_decode, ulaw_encode
from echo.pipeline.session import VoiceSession
from echo.transports.pacing import pace

log = logging.getLogger("echo.twilio")


def twilio_signature(auth_token: str, url: str, params: dict[str, str]) -> str:
    payload = url + "".join(k + params[k] for k in sorted(params))
    return base64.b64encode(hmac.new(auth_token.encode(), payload.encode(), hashlib.sha1).digest()).decode()


def valid_signature(auth_token: str, url: str, params: dict[str, str], signature: str) -> bool:
    return hmac.compare_digest(twilio_signature(auth_token, url, params), signature or "")


def twiml(stream_url: str, agent: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Response><Connect>'
        f'<Stream url={quoteattr(stream_url)}><Parameter name="agent" value={quoteattr(agent)}/></Stream>'
        "</Connect></Response>"
    )


async def handle_media_stream(ws: WebSocket, app_state: Any) -> None:
    await ws.accept()
    session: VoiceSession | None = None
    stream_sid = ""
    stop = asyncio.Event()
    tasks: list[asyncio.Task[None]] = []
    outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def send_audio(frame: np.ndarray) -> None:
        await ws.send_text(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": stream_sid,
                    "media": {"payload": base64.b64encode(ulaw_encode(frame)).decode()},
                }
            )
        )

    async def control() -> None:
        while True:
            event = await outbox.get()
            if event.get("type") == "interrupt":
                await ws.send_text(json.dumps({"event": "clear", "streamSid": stream_sid}))
            elif event.get("type") == "end":
                stop.set()
                return

    try:
        while not stop.is_set():
            raw = await ws.receive_text()
            msg = json.loads(raw)
            kind = msg.get("event")
            if kind == "start":
                stream_sid = msg["start"]["streamSid"]
                params = msg["start"].get("customParameters") or {}
                engines = await app_state.engines_for(params.get("agent") or app_state.settings.default_agent)
                session = VoiceSession(
                    engines,
                    out_rate=8000,
                    emit=outbox.put_nowait,
                    transport="twilio",
                    session_id=msg["start"].get("callSid"),
                )
                app_state.register(session)
                tasks = [
                    asyncio.create_task(pace(session.playout, send_audio, lead_ms=200, stop=stop)),
                    asyncio.create_task(control()),
                ]
                await session.start()
            elif kind == "media" and session is not None:
                if msg["media"].get("track", "inbound") == "inbound":
                    await session.push_audio(ulaw_decode(base64.b64decode(msg["media"]["payload"])), 8000)
            elif kind == "stop":
                break
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks:
            t.cancel()
        if session is not None:
            app_state.unregister(session)
        await asyncio.shield(_close(session, ws))


async def _close(session: VoiceSession | None, ws: WebSocket) -> None:
    if session is not None:
        await session.close()
    with contextlib.suppress(Exception):
        await ws.close()
