from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

from echo.bench.synth import silence, speech
from echo.config import BargeInConfig
from echo.engines.asr import ScriptedASR
from echo.engines.llm import last_user_text
from echo.pipeline.playout import Playout
from echo.pipeline.session import State, VoiceSession
from tests.conftest import offline_engines


def test_playout_tracks_heard_text() -> None:
    p = Playout(16000)
    p.add(1, "Hello there friend.", np.zeros(1600, np.int16))
    p.end_sentence(1)
    p.add(2, "one two three four", np.zeros(3200, np.int16))
    p.end_sentence(2)
    for _ in range(5):
        p.next_frame()  # 5 x 320 samples = all of sentence 1
    assert p.heard_text() == "Hello there friend."
    for _ in range(5):
        p.next_frame()  # half of sentence 2
    assert p.heard_text() == "Hello there friend. one two"
    assert p.heard_text(only={2}) == "one two"
    p.lead_frames = 5  # 5 frames still in the client's buffer: they were not heard yet
    assert p.heard_text() == "Hello there friend."
    assert p.interrupt() == "Hello there friend." and not p.active


class Harness:
    def __init__(self, session: VoiceSession) -> None:
        self.s = session
        self.frames_out = 0
        self._drain = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            if self.s.playout.next_frame() is not None:
                self.frames_out += 1
            await asyncio.sleep(0.005)  # faster than real time: tests stay quick

    async def feed(self, pcm: np.ndarray, *, step: float = 0.005) -> None:
        for i in range(0, len(pcm), 320):
            await self.s.push_audio(pcm[i : i + 320], 16000)
            await asyncio.sleep(step)

    async def idle(self, seconds: float) -> None:
        await self.feed(silence(seconds))

    async def settle(self, timeout: float = 10.0) -> None:
        """Keep the line open (silence) until the agent has finished speaking."""
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            await self.feed(silence(0.1))
            if not self.s.agent_active and self.s.responder is None and not self.s._in_speech:
                return

    async def stop(self) -> None:
        self._drain.cancel()
        await self.s.close()


async def make(engines: Any, events: list[dict[str, Any]]) -> Harness:
    s = VoiceSession(engines, out_rate=16000, emit=events.append)
    await s.start()
    return Harness(s)


async def test_turn_then_reply_and_history() -> None:
    events: list[dict[str, Any]] = []
    h = await make(offline_engines(["What time is it?"], greeting="Hi."), events)
    await h.idle(0.6)
    await h.feed(speech(0.8))
    await h.idle(2.0)
    await h.settle()
    s = h.s
    assert [m["role"] for m in s.history] == ["user", "assistant"]
    assert s.history[0]["content"] == "What time is it?"  # greeting is not in history (it lives in the prompt)
    assert "You opened the call by saying" in s.system_prompt()
    states = [e["state"] for e in events if e["type"] == "state"]
    assert states[:2] == ["speaking", "listening"] and "thinking" in states and states[-1] == "listening"
    t = s.timelines[0]
    assert t.turn == 1 and t.user_text == "What time is it?" and not t.interrupted
    stages = t.stage_ms()
    assert {"endpointing_ms", "llm_ttft_ms", "voice_to_voice_ms"} <= set(stages)
    assert 200 <= stages["endpointing_ms"] <= 700  # a complete question: short endpoint
    assert any(e["type"] == "metrics" for e in events)
    await h.stop()


async def test_incomplete_turn_waits_longer() -> None:
    events: list[dict[str, Any]] = []
    h = await make(offline_engines(["I would like to book a flight to"]), events)
    await h.feed(speech(0.8), step=0.02)  # real time: endpointing is measured on the wall clock
    await h.feed(silence(2.0), step=0.02)
    await h.settle()
    t = h.s.timelines[0]
    assert t.eot_probability is not None and t.eot_probability < 0.3
    assert t.stage_ms()["endpointing_ms"] >= 900
    await h.stop()


async def test_pause_mid_turn_does_not_end_it() -> None:
    events: list[dict[str, Any]] = []
    h = await make(offline_engines(["so I was thinking and then I decided."]), events)
    await h.feed(speech(0.6))
    await h.idle(0.5)  # shorter than the endpoint for an incomplete-sounding turn
    await h.feed(speech(0.6))
    await h.idle(2.0)
    await h.settle()
    assert len([m for m in h.s.history if m["role"] == "user"]) == 1
    await h.stop()


async def test_barge_in_truncates_to_heard_text_and_notes_it() -> None:
    long = "This is a long answer that keeps going. It has several sentences. And here is one more for good measure."
    events: list[dict[str, Any]] = []
    eng = offline_engines(
        ["first question?", "stop please."], lambda msgs: long if "first" in last_user_text(msgs) else "Okay."
    )
    h = await make(eng, events)
    await h.feed(speech(0.8))
    await h.idle(0.9)  # agent starts answering
    assert h.s.agent_active
    await h.feed(speech(0.8))  # caller talks over it
    await h.idle(1.5)
    await h.settle()
    s = h.s
    intr = [e for e in events if e["type"] == "interrupt"]
    assert len(intr) == 1
    heard = intr[0]["heard"]
    assert heard and long.startswith(heard[:20]) and len(heard) < len(long)
    assert s.timelines[0].interrupted and s.timelines[0].agent_text == heard
    second_user = [m for m in s.history if m["role"] == "user"][1]["content"]
    assert second_user.startswith("[You were interrupted. The caller only heard") and "stop please." in second_user
    assert s.history[-1]["role"] == "assistant"
    await h.stop()


async def test_backchannel_does_not_interrupt_when_words_required() -> None:
    events: list[dict[str, Any]] = []
    eng = offline_engines(
        ["question?", "uh-huh"],
        lambda m: "A long reply. " * 6,
        barge_in=BargeInConfig(min_speech_ms=200, confirm_words=1),
    )
    h = await make(eng, events)
    await h.feed(speech(0.8))
    await h.idle(0.8)
    await h.feed(speech(0.6))  # "uh-huh"
    assert not any(e["type"] == "interrupt" for e in events)
    await h.stop()


async def test_tool_round_trip_keeps_pairs_together() -> None:
    def policy(msgs: list[dict[str, Any]]) -> Any:
        last = msgs[-1]
        if isinstance(last["content"], list):
            return "It shipped yesterday."
        return {"tool": "order_status", "input": {"order_id": "A100"}}

    events: list[dict[str, Any]] = []
    h = await make(offline_engines(["where is order A100?"], policy), events)
    await h.feed(speech(0.8))
    await h.idle(2.5)
    await h.settle()
    roles = [(m["role"], m["content"][0]["type"] if isinstance(m["content"], list) else "text") for m in h.s.history]
    assert roles == [("user", "text"), ("assistant", "tool_use"), ("user", "tool_result"), ("assistant", "text")]
    assert h.s.timelines[0].tool_calls == ["order_status"]
    assert "Let me check that." in h.s.timelines[0].agent_text  # filler while the tool runs
    await h.stop()


async def test_speculative_generation_hit() -> None:
    class InstantASR(ScriptedASR):
        def stream(self) -> Any:
            st = super().stream()
            st.samples = 10**9  # partials already contain the full transcript
            return st

    events: list[dict[str, Any]] = []
    eng = offline_engines(asr=InstantASR(["What is the time?"]))
    h = await make(eng, events)
    await h.feed(speech(0.8))
    await h.idle(1.5)
    await h.settle()
    t = h.s.timelines[0]
    assert t.speculative_hit
    assert h.s.history[0]["content"] == "What is the time?"
    await h.stop()


async def test_empty_transcript_is_ignored_and_end_call_hangs_up() -> None:
    events: list[dict[str, Any]] = []
    h = await make(offline_engines([""]), events)
    await h.feed(speech(0.5))
    await h.idle(1.6)
    assert h.s.history == [] and h.s.state == State.LISTENING
    await h.stop()

    events = []
    eng = offline_engines(
        ["bye"],
        lambda m: (
            {"tool": "end_call", "input": {}, "say": "Goodbye!"}
            if not isinstance(m[-1]["content"], list)
            else "Bye now."
        ),
    )
    h = await make(eng, events)
    await h.feed(speech(0.6))
    await h.idle(2.5)
    for _ in range(100):
        if h.s.closed.is_set():
            break
        await asyncio.sleep(0.05)
    assert any(e["type"] == "end" for e in events) and h.s.closed.is_set()
    await h.stop()
