"""WebRTC transport (aiortc): Opus over SRTP with the browser's own echo cancellation and jitter buffering.

`POST /webrtc/offer` takes the browser's SDP offer and returns the answer. Inbound audio frames feed the session;
an outbound track pulls 20 ms frames from the session's playout at 48 kHz; events travel on a data channel.
"""

from __future__ import annotations

import asyncio
import fractions
import json
import logging
import time
from typing import Any

import numpy as np

from echo.pipeline.playout import Playout
from echo.pipeline.session import VoiceSession

log = logging.getLogger("echo.webrtc")
RATE = 48000
FRAME = RATE // 50


def _track_base() -> Any:
    from aiortc import MediaStreamTrack

    return MediaStreamTrack


class AgentAudioTrack(_track_base()):  # type: ignore[misc]
    kind = "audio"

    def __init__(self, playout: Playout) -> None:
        super().__init__()
        self.playout = playout
        self.playout.lead_frames = 3  # browser jitter buffer
        self._pts = 0
        self._start: float | None = None

    async def recv(self) -> Any:
        import av

        if self._start is None:
            self._start = time.monotonic()
        target = self._start + self._pts / RATE
        delay = target - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        pcm = self.playout.next_frame()
        if pcm is None or len(pcm) != FRAME:
            pcm = np.zeros(FRAME, dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, RATE)
        self._pts += FRAME
        return frame


async def handle_offer(offer: dict[str, str], app_state: Any, agent: str) -> dict[str, str]:
    from aiortc import RTCPeerConnection, RTCSessionDescription

    engines = await app_state.engines_for(agent)
    pc = RTCPeerConnection()
    background: set[asyncio.Task[None]] = set()  # strong references: the loop only keeps weak ones
    channel: dict[str, Any] = {}
    backlog: list[str] = []

    def emit(event: dict[str, Any]) -> None:
        text = json.dumps(event)
        dc = channel.get("dc")
        if dc is not None and dc.readyState == "open":
            dc.send(text)
        else:
            backlog.append(text)

    session = VoiceSession(engines, out_rate=RATE, emit=emit, transport="webrtc")
    app_state.register(session)
    pc.addTrack(AgentAudioTrack(session.playout))

    @pc.on("datachannel")
    def on_datachannel(dc: Any) -> None:
        channel["dc"] = dc
        for text in backlog:
            dc.send(text)
        backlog.clear()

    @pc.on("track")
    def on_track(track: Any) -> None:
        if track.kind != "audio":
            return

        async def consume() -> None:
            started = False
            while True:
                try:
                    frame = await track.recv()
                except Exception:
                    return
                if not started:
                    started = True
                    await session.start()
                arr = frame.to_ndarray()
                channels = len(frame.layout.channels)
                pcm = arr.reshape(-1, channels).mean(axis=1).astype(np.int16) if channels > 1 else arr.reshape(-1)
                await session.push_audio(pcm.astype(np.int16), frame.sample_rate)

        task = asyncio.create_task(consume())
        background.add(task)
        task.add_done_callback(background.discard)

    @pc.on("connectionstatechange")
    async def on_state() -> None:
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await session.close()
            app_state.unregister(session)
            await pc.close()

    async def end_watch() -> None:
        await session.closed.wait()
        await pc.close()

    watch = asyncio.create_task(end_watch())
    background.add(watch)
    watch.add_done_callback(background.discard)
    await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type=offer["type"]))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "session_id": session.session_id}
