"""Send outgoing audio at real-time pace with a small lead.

Clients buffer what they receive, so audio sent far ahead of playback would keep playing after a barge-in and
would make "what the user heard" unknowable. Pacing keeps at most `lead_ms` in flight; `Playout.lead_frames`
tells the interruption logic how much of the sent audio was probably not heard yet.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import numpy as np

from echo.pipeline.playout import Playout


async def pace(
    playout: Playout,
    send: Callable[[np.ndarray], Awaitable[None]],
    *,
    lead_ms: int = 100,
    frame_ms: int = 20,
    stop: asyncio.Event | None = None,
) -> None:
    playout.lead_frames = max(0, lead_ms // frame_ms)
    frame_s = frame_ms / 1000
    t0: float | None = None
    sent = 0
    while stop is None or not stop.is_set():
        if not playout.active:
            t0, sent = None, 0
            await asyncio.sleep(frame_s / 2)
            continue
        now = time.monotonic()
        if t0 is None:
            t0 = now
        ahead = t0 + sent * frame_s - now  # seconds of audio sent beyond real time
        if ahead > lead_ms / 1000:
            await asyncio.sleep(min(frame_s, ahead - lead_ms / 1000))
            continue
        frame = playout.next_frame()
        if frame is None:
            continue
        await send(frame)
        sent += 1
