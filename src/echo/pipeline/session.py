"""One voice conversation: audio in -> VAD -> streaming ASR -> turn detection -> LLM -> TTS -> audio out.

States: LISTENING -> USER_SPEAKING -> (pause) -> THINKING -> SPEAKING -> LISTENING, with barge-in from
THINKING/SPEAKING back to USER_SPEAKING.

Latency techniques:
* the ASR final decode is prefetched as soon as the user pauses (it overlaps the endpointing wait);
* endpointing adapts to the transcript: complete-sounding turns end after ~250 ms of silence, incomplete ones wait
  up to 1.5 s;
* **speculative generation**: during the endpointing wait the LLM (and TTS) start on the current transcript with
  output held back; if the turn ends with the same transcript the held response is released at once, otherwise it
  is discarded;
* the LLM stream is cut into clauses and each is synthesised while earlier ones play.

Conversation state stays consistent under interruption: history is append-only (thinking blocks are passed back
unchanged), a reply cut off mid-generation is recorded as only the words the user heard, and a reply completed but
not fully heard is annotated in the user's next message.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import uuid
from collections import deque
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import numpy as np

from echo.audio.frames import FrameChunker, Resampler
from echo.engines.asr import ASRStream
from echo.engines.llm import Completed, TextDelta
from echo.engines.tools import ToolContext
from echo.engines.vad import WINDOW
from echo.pipeline.engines import Engines
from echo.pipeline.metrics import METRICS, Metrics, TurnTimeline
from echo.pipeline.playout import Playout
from echo.pipeline.text import SentenceChunker

log = logging.getLogger("echo.session")
WINDOW_MS = WINDOW * 1000 // 16000  # 32 ms
Emit = Callable[[dict[str, Any]], None]


class State(StrEnum):
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    THINKING = "thinking"
    SPEAKING = "speaking"
    CLOSED = "closed"


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


class Responder:
    """Generates and voices one agent reply. Output is held back until `release()` (speculative mode)."""

    def __init__(
        self,
        session: VoiceSession,
        convo: list[dict[str, Any]],
        timeline: TurnTimeline,
        *,
        held: bool,
        fixed_text: str | None = None,
    ) -> None:
        self.s = session
        self.convo = convo
        self.timeline = timeline
        self.fixed_text = fixed_text
        self.released = asyncio.Event()
        if not held:
            self.released.set()
        self.committed: list[dict[str, Any]] = []  # complete messages produced (assistant / tool results)
        self.final = False  # True once the final assistant message is committed
        self.spoken_parts: list[str] = []
        self.buffered_events: list[dict[str, Any]] = []
        self.sentence_ids: list[int] = []
        self._sentences: asyncio.Queue[str | None] = asyncio.Queue()
        self.task = asyncio.create_task(self._run(), name="responder")

    def release(self) -> None:
        for e in self.buffered_events:
            self.s.emit(e)
        self.buffered_events.clear()
        self.released.set()

    def _emit(self, event: dict[str, Any]) -> None:
        if self.released.is_set():
            self.s.emit(event)
        else:
            self.buffered_events.append(event)

    async def cancel(self) -> None:
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self.task

    async def _tts_worker(self) -> None:
        tts = self.s.engines.tts
        resample = Resampler(tts.sample_rate, self.s.playout.rate)
        while True:
            text = await self._sentences.get()
            if text is None:
                return
            sid = self.s.next_sentence_id()
            self.sentence_ids.append(sid)
            async for pcm in tts.synthesize(text):
                if self.timeline.tts_first_audio is None:
                    self.timeline.tts_first_audio = TurnTimeline.now()
                out = resample(pcm)
                await self.released.wait()
                if len(out):
                    self.s.playout.add(sid, text, out)
            tail = resample(np.zeros(0, dtype=np.int16), last=True)
            await self.released.wait()
            if len(tail):
                self.s.playout.add(sid, text, tail)
            self.s.playout.end_sentence(sid)
            self.spoken_parts.append(text)

    def _queue_text(self, text: str) -> None:
        if self.timeline.first_chunk is None:
            self.timeline.first_chunk = TurnTimeline.now()
        self._sentences.put_nowait(text)

    async def _run(self) -> None:
        tts_task = asyncio.create_task(self._tts_worker())
        try:
            if self.fixed_text is not None:
                self.timeline.llm_start = self.timeline.llm_first_token = TurnTimeline.now()
                self._emit({"type": "agent_text", "delta": self.fixed_text})
                self._queue_text(self.fixed_text)
                self.final = True
            else:
                await self._generate()
            self._sentences.put_nowait(None)
            await tts_task
        finally:
            if not tts_task.done():
                tts_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await tts_task

    async def _generate(self) -> None:
        eng = self.s.engines
        tools = {t.name: t for t in eng.tools}
        defs = [t.definition() for t in eng.tools]
        system = self.s.system_prompt()
        for _round in range(eng.agent.max_tool_rounds + 1):
            chunker = SentenceChunker()
            self.timeline.llm_start = self.timeline.llm_start or TurnTimeline.now()
            completed: Completed | None = None
            async for ev in eng.llm.stream(system, self.convo, defs):
                if isinstance(ev, TextDelta):
                    if self.timeline.llm_first_token is None:
                        self.timeline.llm_first_token = TurnTimeline.now()
                    self._emit({"type": "agent_text", "delta": ev.text})
                    for chunk in chunker.push(ev.text):
                        self._queue_text(chunk)
                else:
                    completed = ev
            rest = chunker.flush()
            if rest:
                self._queue_text(rest)
            if completed is None:
                return
            assistant = {"role": "assistant", "content": completed.content}
            if completed.stop_reason == "refusal":
                self._queue_text("Sorry, I can't help with that.")
                self.final = True
                return
            uses = completed.tool_uses
            if not uses or completed.stop_reason == "max_tokens":
                self.convo.append(assistant)
                self.committed.append(assistant)
                self.final = True
                return
            # tools: say a filler if nothing was said yet, run them concurrently, commit call + results together
            if not chunker.emitted:
                filler = next(
                    (tools[u["name"]].filler for u in uses if u["name"] in tools and tools[u["name"]].filler), None
                )
                if filler:
                    self._queue_text(filler)
            ctx = ToolContext(self.s.session_id, self.s.emit, self.s.request_end)

            async def run(u: dict[str, Any], ctx: ToolContext = ctx) -> dict[str, Any]:
                tool = tools.get(u["name"])
                self.timeline.tool_calls.append(u["name"])
                if tool is None:
                    return {
                        "type": "tool_result",
                        "tool_use_id": u["id"],
                        "is_error": True,
                        "content": f"Unknown tool {u['name']}",
                    }
                out, err = await tool.run(u.get("input") or {}, ctx)
                return {
                    "type": "tool_result",
                    "tool_use_id": u["id"],
                    "content": out,
                    **({"is_error": True} if err else {}),
                }

            results = await asyncio.gather(*(run(u) for u in uses))
            result_msg = {"role": "user", "content": list(results)}
            self.convo += [assistant, result_msg]
            self.committed += [assistant, result_msg]
        self._queue_text("Sorry, I'm having trouble with that right now.")
        self.final = True


class VoiceSession:
    def __init__(
        self,
        engines: Engines,
        *,
        out_rate: int,
        emit: Emit,
        transport: str = "ws",
        session_id: str | None = None,
        metrics: Metrics = METRICS,
    ) -> None:
        self.engines = engines
        self.agent = engines.agent
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.transport = transport
        self._emit_cb = emit
        self.metrics = metrics
        self.vad = engines.new_vad()
        self.playout = Playout(out_rate)
        self.playout.on_frame = self._on_frame
        self.history: list[dict[str, Any]] = []
        self.timelines: list[TurnTimeline] = []
        self.state = State.LISTENING
        self._resamplers: dict[int, Resampler] = {}
        self._chunker = FrameChunker(WINDOW)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self.agent.vad.pre_roll_ms // WINDOW_MS))
        self._in_speech = False
        self._speech_run_ms = 0
        self._silence_ms = 0
        self._utt_speech_ms = 0
        self._last_voiced: float | None = None
        self._asr: ASRStream | None = None
        self._turn: TurnTimeline | None = None
        self._partial = ""
        self._partial_task: asyncio.Task[None] | None = None
        self._eval_task: asyncio.Task[None] | None = None
        self._required_ms = self.agent.turn.max_endpoint_ms
        self._ending = False
        self.responder: Responder | None = None
        self.speculative: Responder | None = None
        self._spec_text = ""
        self._spec_msg: dict[str, Any] = {}
        self._pending_note: str | None = None
        self._sentence_id = 0
        self._turn_counter = 0
        self._watch_task: asyncio.Task[None] | None = None
        self.end_reason: str | None = None
        self.closed = asyncio.Event()

    # ------------------------------------------------------------------ plumbing
    def emit(self, event: dict[str, Any]) -> None:
        try:
            self._emit_cb(event)
        except Exception:  # a broken client must not break the pipeline
            log.exception("emit failed")

    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.state = state
            self.emit({"type": "state", "state": state.value})

    def next_sentence_id(self) -> int:
        self._sentence_id += 1
        return self._sentence_id

    def system_prompt(self) -> str:
        prompt = self.agent.system_prompt
        if self.agent.greeting:
            prompt += f'\n\nYou opened the call by saying: "{self.agent.greeting}"'
        return prompt

    def request_end(self, reason: str) -> None:
        self.end_reason = reason

    @property
    def agent_active(self) -> bool:
        return (self.responder is not None and not self.responder.task.done()) or self.playout.active

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.metrics.sessions.labels(self.transport).inc()
        self.metrics.sessions_total.labels(self.transport).inc()
        self._watch_task = asyncio.create_task(self._watch())
        if self.agent.greeting:
            t = TurnTimeline(turn=0)
            self.responder = Responder(self, [], t, held=False, fixed_text=self.agent.greeting)
            self._set_state(State.SPEAKING)

    async def close(self) -> None:
        if self.state == State.CLOSED:
            return
        self._set_state(State.CLOSED)
        for task in (self._partial_task, self._eval_task, self._watch_task):
            if task is not None:
                task.cancel()
        for r in (self.responder, self.speculative):
            if r is not None:
                await r.cancel()
        if self._asr is not None:
            await self._asr.aclose()
        self.metrics.sessions.labels(self.transport).dec()
        self.closed.set()

    async def _watch(self) -> None:
        """Ends the agent's turn when its audio has drained; hangs up after an end_call."""
        while True:
            await asyncio.sleep(0.02)
            r = self.responder
            if r is not None and r.task.done() and not self.playout.active:
                self._finish_response(r, interrupted=False)
                if self.end_reason:
                    self.emit({"type": "end", "reason": self.end_reason})
                    await self.close()
                    return

    def _finish_response(self, r: Responder, *, interrupted: bool, heard: str = "") -> None:
        self.responder = None
        self.playout.forget(r.sentence_ids)
        if r.task.done() and not r.task.cancelled() and r.task.exception() is not None:
            exc = r.task.exception()
            log.error("response failed: %r", exc)
            self.metrics.errors.labels("response").inc()
            self.emit({"type": "error", "stage": "response", "message": str(exc)[:300]})
        if r.fixed_text is None:  # greetings live in the system prompt
            self.history += r.committed
            if interrupted and not r.final and heard:
                self.history.append({"role": "assistant", "content": heard + " -"})
            elif interrupted and r.final:
                full = " ".join(r.spoken_parts)
                if heard and _norm(heard) != _norm(full):
                    self._pending_note = f'[You were interrupted. The caller only heard: "{heard}"]'
                elif not heard:
                    self._pending_note = "[You were interrupted before the caller heard your reply.]"
            self._trim_history()
        t = r.timeline
        t.interrupted = interrupted
        t.agent_text = heard if interrupted else " ".join(r.spoken_parts)
        if t.turn > 0:
            self.timelines.append(t)
            self.metrics.observe_turn(t)
            self.emit({"type": "metrics", "turn": t.to_json()})
        if not interrupted and self.state != State.USER_SPEAKING:
            self._set_state(State.LISTENING)

    def _trim_history(self) -> None:
        h = self.history
        if len(h) <= self.agent.max_history_messages:
            return
        cut = len(h) - self.agent.max_history_messages
        while cut < len(h) and not (h[cut]["role"] == "user" and _is_plain_user(h[cut])):
            cut += 1
        self.history = h[cut:]

    def _on_frame(self, sid: int) -> None:
        r = self.responder
        if r is not None and r.timeline.first_audio_out is None and sid in r.sentence_ids:
            r.timeline.first_audio_out = TurnTimeline.now()
            self._set_state(State.SPEAKING)

    # ------------------------------------------------------------------ audio in
    async def push_audio(self, pcm: np.ndarray, rate: int) -> None:
        if self.state == State.CLOSED:
            return
        if rate != 16000:
            rs = self._resamplers.get(rate)
            if rs is None:
                rs = self._resamplers[rate] = Resampler(rate, 16000)
            pcm = rs(pcm)
        for window in self._chunker.push(pcm):
            await self._on_window(window)

    async def _on_window(self, window: np.ndarray) -> None:
        cfg = self.agent.vad
        p = self.vad(window)
        now = TurnTimeline.now()
        voiced = p >= (cfg.neg_threshold if self._in_speech else cfg.threshold)
        if not self._in_speech:
            self._pre_roll.append(window)
            self._speech_run_ms = self._speech_run_ms + WINDOW_MS if voiced else 0
            if self._speech_run_ms >= cfg.min_speech_ms:
                await self._speech_started(now)
            return
        assert self._asr is not None
        self._asr.push(window)
        if voiced:
            self._last_voiced = now
            self._utt_speech_ms += WINDOW_MS
            if self._silence_ms:
                await self._speech_resumed()
            self._silence_ms = 0
            if self.agent_active and self.agent.barge_in.enabled:
                self._maybe_barge_in()
            return
        self._silence_ms += WINDOW_MS
        if self._silence_ms >= self.agent.turn.eval_after_ms and self._eval_task is None:
            self._eval_task = asyncio.create_task(self._evaluate_pause())
        if self._silence_ms >= self._required_ms and not self._ending:
            self._ending = True
            await self._end_turn()

    async def _speech_started(self, now: float) -> None:
        self._in_speech = True
        self._silence_ms = 0
        self._utt_speech_ms = self._speech_run_ms
        self._last_voiced = now
        if self._asr is None:
            self._asr = self.engines.asr.stream()
            self._turn_counter += 1
            self._turn = TurnTimeline(turn=self._turn_counter, speech_start=now - self._speech_run_ms / 1000)
        for w in self._pre_roll:
            self._asr.push(w)
        self._pre_roll.clear()
        self._partial_task = asyncio.create_task(self._poll_partials())
        if not self.agent_active:
            self._set_state(State.USER_SPEAKING)
        self.emit({"type": "vad", "speech": True})

    async def _speech_resumed(self) -> None:
        """The user kept talking after a pause: the turn is not over."""
        self._required_ms = self.agent.turn.max_endpoint_ms
        if self._eval_task is not None:
            self._eval_task.cancel()
            self._eval_task = None
        if self.speculative is not None:
            await self.speculative.cancel()
            self.speculative = None
            self.metrics.speculative.labels("cancelled").inc()

    async def _poll_partials(self) -> None:
        while self._asr is not None:
            try:
                text = await self._asr.partial()
            except Exception:
                self.metrics.errors.labels("asr").inc()
                text = self._partial
            if text and text != self._partial:
                self._partial = text
                self.emit({"type": "transcript", "final": False, "text": text})
            await asyncio.sleep(0.15)

    def _maybe_barge_in(self) -> None:
        b = self.agent.barge_in
        if self._utt_speech_ms < b.min_speech_ms:
            return
        if b.confirm_words:
            words = [w.strip(".,!?").lower() for w in self._partial.split()]
            if len(words) < b.confirm_words or all(w in b.backchannels for w in words):
                return
        asyncio.get_running_loop().create_task(self.interrupt())

    async def interrupt(self) -> None:
        r = self.responder
        if r is None and not self.playout.active:
            return
        heard = self.playout.interrupt(set(r.sentence_ids) if r is not None else None)
        self.metrics.interruptions.inc()
        self.emit({"type": "interrupt", "heard": heard})
        if r is not None:
            await r.cancel()
            self._finish_response(r, interrupted=True, heard=heard)
        self._set_state(State.USER_SPEAKING if self._in_speech else State.LISTENING)

    # ------------------------------------------------------------------ end of turn
    async def _evaluate_pause(self) -> None:
        assert self._asr is not None
        cfg = self.agent.turn
        self._asr.prefetch()
        text = self._partial or await self._asr.partial()
        p = await self.engines.turn.probability(text, self.history)
        self._required_ms = int(cfg.max_endpoint_ms - p * (cfg.max_endpoint_ms - cfg.min_endpoint_ms))
        if self._turn is not None:
            self._turn.eot_probability = round(p, 3)
        if self.agent.speculative and text and p >= 0.5 and self.speculative is None and not self.agent_active:
            self._spec_text = text
            self._spec_msg = self._user_message(text)
            convo = [*self.history, self._spec_msg]
            t = TurnTimeline(turn=-1)
            self.speculative = Responder(self, convo, t, held=True)
            self.metrics.speculative.labels("started").inc()

    def _user_message(self, text: str) -> dict[str, Any]:
        if self._pending_note:
            return {"role": "user", "content": f"{self._pending_note}\n{text}"}
        return {"role": "user", "content": text}

    async def _end_turn(self) -> None:
        asr, t = self._asr, self._turn
        self._asr, self._turn = None, None
        self._in_speech = False
        self._speech_run_ms = self._silence_ms = self._utt_speech_ms = 0
        self._required_ms = self.agent.turn.max_endpoint_ms
        if self._partial_task is not None:
            self._partial_task.cancel()
        if self._eval_task is not None and not self._eval_task.done():
            self._eval_task.cancel()
        self._eval_task = None
        self._partial = ""
        try:
            if asr is None or t is None:
                return
            t.speech_end = self._last_voiced
            t.end_of_turn = TurnTimeline.now()
            text = (await asr.finalize()).strip()
            await asr.aclose()
            t.asr_final = TurnTimeline.now()
            spec, self.speculative = self.speculative, None
            if not text:
                if spec is not None:
                    await spec.cancel()
                if not self.agent_active:
                    self._set_state(State.LISTENING)
                return
            t.user_text = text
            self.emit({"type": "transcript", "final": True, "text": text})
            if self.responder is not None:  # still talking (barge-in disabled): stop for the new turn
                await self.interrupt()
            hit = spec is not None and _norm(self._spec_text) == _norm(text)
            # on a hit, history keeps the exact message the speculative LLM call saw
            msg = self._spec_msg if hit else self._user_message(text)
            self._pending_note = None
            self.history.append(msg)
            if spec is not None and hit:
                spec.timeline.turn = t.turn
                for f in ("llm_start", "llm_first_token", "first_chunk", "tts_first_audio"):
                    setattr(t, f, getattr(spec.timeline, f))
                spec.timeline = t
                t.speculative_hit = True
                self.metrics.speculative.labels("hit").inc()
                self.responder = spec
                spec.release()
            else:
                if spec is not None:
                    await spec.cancel()
                    self.metrics.speculative.labels("miss").inc()
                self.responder = Responder(self, list(self.history), t, held=False)
            self._set_state(State.THINKING)
        finally:
            self._ending = False


def _is_plain_user(msg: dict[str, Any]) -> bool:
    c = msg["content"]
    return isinstance(c, str) or not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)
