"""Outgoing audio with an exact record of what the listener has heard.

Audio is queued per *sentence*; transports pull fixed-size frames at real-time pace. When the user barges in,
`interrupt()` drops everything not yet played and returns the text the user actually heard: whole sentences
already played, plus the proportional share of words of the sentence in progress. That text (not the full
generated reply) is what goes into the conversation history.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class _Sentence:
    text: str
    samples: int = 0
    played: int = 0
    complete: bool = False


class Playout:
    def __init__(self, rate: int, frame_ms: int = 20) -> None:
        self.rate = rate
        self.frame = rate * frame_ms // 1000
        self.frames: deque[tuple[np.ndarray, int]] = deque()
        self._pending = np.zeros(0, dtype=np.int16)
        self._pending_sid = -1
        self.sentences: dict[int, _Sentence] = {}
        self.order: list[int] = []
        self.on_frame: Callable[[int], None] | None = None  # called with the sentence id of each frame sent
        self.lead_frames = 0  # frames the transport sends ahead of playback (subtracted when interrupted)
        self._sent_recent: deque[int] = deque(maxlen=256)

    # -------------------------------------------------------------- producer side
    def add(self, sid: int, text: str, pcm: np.ndarray) -> None:
        s = self.sentences.get(sid)
        if s is None:
            s = self.sentences[sid] = _Sentence(text)
            self.order.append(sid)
        s.samples += len(pcm)
        if self._pending_sid not in (-1, sid) and len(self._pending):
            self._emit_pending(pad=True)
        self._pending_sid = sid
        self._pending = np.concatenate([self._pending, pcm.astype(np.int16, copy=False)])
        while len(self._pending) >= self.frame:
            self.frames.append((self._pending[: self.frame], sid))
            self._pending = self._pending[self.frame :]

    def end_sentence(self, sid: int) -> None:
        if sid in self.sentences:
            self.sentences[sid].complete = True
        if self._pending_sid == sid and len(self._pending):
            self._emit_pending(pad=True)

    def _emit_pending(self, pad: bool) -> None:
        frame = self._pending
        if pad and len(frame) < self.frame:
            frame = np.concatenate([frame, np.zeros(self.frame - len(frame), dtype=np.int16)])
        self.frames.append((frame, self._pending_sid))
        self._pending = np.zeros(0, dtype=np.int16)

    # -------------------------------------------------------------- consumer side
    @property
    def active(self) -> bool:
        return bool(self.frames) or len(self._pending) > 0

    def next_frame(self) -> np.ndarray | None:
        if not self.frames:
            return None
        frame, sid = self.frames.popleft()
        s = self.sentences.get(sid)
        if s is not None:
            s.played = min(s.samples, s.played + len(frame))
        self._sent_recent.append(sid)
        if self.on_frame is not None:
            self.on_frame(sid)
        return frame

    # -------------------------------------------------------------- interruption
    def heard_text(self, only: set[int] | None = None) -> str:
        """Text the listener heard so far (adjusted for frames sent but still in the transport's buffer),
        optionally restricted to the sentences of one reply."""
        unplayed_lead = self.lead_frames * self.frame
        played = {sid: s.played for sid, s in self.sentences.items()}
        for sid in reversed(self._sent_recent):
            if unplayed_lead <= 0:
                break
            take = min(unplayed_lead, played.get(sid, 0))
            played[sid] = played.get(sid, 0) - take
            unplayed_lead -= take
        parts = []
        for sid in self.order:
            if only is not None and sid not in only:
                continue
            s = self.sentences[sid]
            p = played[sid]
            if p <= 0:
                break
            if s.complete and p >= s.samples:
                parts.append(s.text)
                continue
            words = s.text.split()
            k = int(len(words) * p / max(s.samples, 1))
            if k:
                parts.append(" ".join(words[:k]))
            break
        return " ".join(parts).strip()

    def interrupt(self, only: set[int] | None = None) -> str:
        heard = self.heard_text(only)
        self.reset()
        return heard

    def forget(self, sids: list[int]) -> None:
        """Drop bookkeeping of fully played sentences (called when a reply finishes)."""
        queued = {sid for _f, sid in self.frames} | ({self._pending_sid} if len(self._pending) else set())
        for sid in sids:
            if sid not in queued:
                self.sentences.pop(sid, None)
        self.order = [sid for sid in self.order if sid in self.sentences]

    def reset(self) -> None:
        self.frames.clear()
        self._pending = np.zeros(0, dtype=np.int16)
        self._pending_sid = -1
        self.sentences.clear()
        self.order.clear()
        self._sent_recent.clear()
