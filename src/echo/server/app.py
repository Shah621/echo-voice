"""HTTP / WebSocket server: browser client, WebSocket and WebRTC sessions, Twilio telephony, metrics."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import AsyncIterator
from importlib import resources
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from echo.config import AgentConfig, Settings, get_settings
from echo.pipeline.engines import Engines
from echo.pipeline.metrics import METRICS
from echo.pipeline.session import VoiceSession
from echo.telephony.twilio import handle_media_stream, twiml, valid_signature
from echo.transports.websocket import handle_websocket

log = logging.getLogger("echo.server")


class AppState:
    def __init__(self, settings: Settings, preloaded: dict[str, Engines] | None = None) -> None:
        self.settings = settings
        self.engines: dict[str, Engines] = dict(preloaded or {})
        self._locks: dict[str, asyncio.Lock] = {}
        self.sessions: dict[str, VoiceSession] = {}
        self.recent: deque[dict[str, Any]] = deque(maxlen=200)

    @property
    def active_sessions(self) -> int:
        return len(self.sessions)

    def agents(self) -> list[str]:
        names = set(self.engines)
        d = Path(self.settings.agents_dir)
        if d.is_dir():
            names |= {p.stem for p in d.glob("*.yaml")}
        return sorted(names)

    async def engines_for(self, name: str) -> Engines:
        if name in self.engines:
            return self.engines[name]
        lock = self._locks.setdefault(name, asyncio.Lock())
        async with lock:
            if name not in self.engines:
                path = self.settings.agent_path(name)
                if not path.exists():
                    raise KeyError(f"no agent config {path}")
                agent = AgentConfig.load(path)
                engines = await asyncio.to_thread(Engines.build, agent)  # model loading blocks
                await engines.warmup()
                self.engines[name] = engines
            return self.engines[name]

    def register(self, s: VoiceSession) -> None:
        self.sessions[s.session_id] = s

    def unregister(self, s: VoiceSession) -> None:
        if self.sessions.pop(s.session_id, None) is None:
            return
        self.recent.appendleft(
            {
                "id": s.session_id,
                "transport": s.transport,
                "agent": s.agent.name,
                "turns": [t.to_json() for t in s.timelines],
                "end_reason": s.end_reason,
            }
        )


class Offer(BaseModel):
    sdp: str
    type: str
    agent: str | None = None


def create_app(
    settings: Settings | None = None, *, engines: dict[str, Engines] | None = None, preload: list[str] | None = None
) -> FastAPI:
    settings = settings or get_settings()
    state = AppState(settings, engines)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        for name in preload or []:
            await state.engines_for(name)
        yield
        for s in list(state.sessions.values()):
            await s.close()

    app = FastAPI(title="echo-voice", version="1.0.0", lifespan=lifespan)
    app.state.echo = state

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> dict[str, Any]:
        return {"status": "ready", "loaded_agents": sorted(state.engines), "sessions": state.active_sessions}

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(METRICS.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def ui() -> HTMLResponse:
        return HTMLResponse(resources.files("echo.ui").joinpath("index.html").read_text())

    @app.get("/ui/{name}", include_in_schema=False)
    async def ui_asset(name: str) -> Response:
        if name not in ("worklet.js",):
            raise HTTPException(404)
        return Response(resources.files("echo.ui").joinpath(name).read_text(), media_type="text/javascript")

    @app.get("/api/agents")
    async def agents() -> dict[str, Any]:
        return {"agents": state.agents(), "default": settings.default_agent}

    @app.get("/api/sessions")
    async def sessions() -> dict[str, Any]:
        live = [
            {
                "id": s.session_id,
                "transport": s.transport,
                "agent": s.agent.name,
                "state": s.state.value,
                "turns": len(s.timelines),
            }
            for s in state.sessions.values()
        ]
        return {"active": live, "recent": list(state.recent)[:50]}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await handle_websocket(websocket, state)

    @app.post("/webrtc/offer")
    async def webrtc_offer(offer: Offer) -> dict[str, str]:
        try:
            from echo.transports.webrtc import handle_offer
        except ImportError as exc:
            raise HTTPException(501, "WebRTC needs the `webrtc` extra (aiortc)") from exc
        if state.active_sessions >= settings.max_sessions:
            raise HTTPException(503, "server busy")
        return await handle_offer(offer.model_dump(), state, offer.agent or settings.default_agent)

    @app.post("/telephony/twilio/voice")
    async def twilio_voice(request: Request) -> Response:
        form = {k: str(v) for k, v in (await request.form()).items()}
        if settings.twilio_auth_token:
            url = settings.public_url.rstrip("/") + request.url.path
            if not valid_signature(
                settings.twilio_auth_token, url, form, request.headers.get("X-Twilio-Signature", "")
            ):
                raise HTTPException(403, "invalid Twilio signature")
        ws_url = settings.public_url.replace("https://", "wss://").replace("http://", "ws://").rstrip("/")
        agent = request.query_params.get("agent", settings.default_agent)
        return Response(twiml(f"{ws_url}/telephony/twilio/stream", agent), media_type="application/xml")

    @app.websocket("/telephony/twilio/stream")
    async def twilio_stream(websocket: WebSocket) -> None:
        await handle_media_stream(websocket, state)

    return app


def app_factory() -> FastAPI:
    return create_app()
