from __future__ import annotations

import asyncio
import json
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from echo.bench.synth import silence, speech
from echo.engines.asr import DeepgramASR, ScriptedASR, common_prefix
from echo.engines.llm import ClaudeLLM, Completed, TextDelta
from echo.engines.tools import BUILTIN, ToolContext, resolve_tools, validate
from echo.engines.tts import ToneTTS, speakable
from echo.engines.turn import HeuristicDetector
from echo.engines.vad import EnergyVAD
from echo.pipeline.text import SentenceChunker


def test_energy_vad_separates_speech_and_silence() -> None:
    vad = EnergyVAD()
    quiet = [vad(w) for w in silence(1.0)[: 30 * 512].reshape(-1, 512)]
    loud = [vad(w) for w in speech(1.0)[: 30 * 512].reshape(-1, 512)]
    assert max(quiet) < 0.2 and np.mean(loud) > 0.8


def test_silero_streaming_matches_batched_reference() -> None:
    pytest.importorskip("faster_whisper")
    from faster_whisper.vad import SileroVADModel

    from echo.engines.vad import SileroVAD, bundled_silero_path

    audio = np.concatenate([silence(0.5), speech(1.0), silence(0.5)])
    audio = audio[: len(audio) // 512 * 512]
    ref = SileroVADModel(str(bundled_silero_path()))(audio.astype(np.float32) / 32768.0).reshape(-1)
    vad = SileroVAD()
    ours = np.array([vad(w) for w in audio.reshape(-1, 512)])
    # the batched reference zeroes the tail of its *last* window through a NumPy view; compare the rest
    assert np.allclose(ours[:-1], ref[:-1], atol=1e-4)


@pytest.mark.parametrize(
    ("text", "lo", "hi"),
    [
        ("Yes.", 0.9, 1.0),
        ("What time is it in Tokyo?", 0.9, 1.0),
        ("I'd like to book a flight to", 0.0, 0.2),
        ("um", 0.0, 0.1),
        ("My order number is,", 0.0, 0.1),
        ("The package was damaged.", 0.8, 1.0),
        ("", 0.1, 0.3),
    ],
)
async def test_heuristic_turn_detector(text: str, lo: float, hi: float) -> None:
    p = await HeuristicDetector().probability(text, [])
    assert lo <= p <= hi


def test_sentence_chunker() -> None:
    c = SentenceChunker()
    out: list[str] = []
    for tok in [
        "Dr.",
        "Smith",
        "said",
        "the",
        "total",
        "is",
        "3.50",
        "dollars.",
        "That",
        "is",
        "great!",
        "Shall",
        "we",
        "go?",
    ]:
        out += c.push(tok + " ")
    rest = c.flush()
    assert out == ["Dr. Smith said the total is 3.50 dollars.", "That is great! Shall we go?"] or out + (
        [rest] if rest else []
    ) == ["Dr. Smith said the total is 3.50 dollars.", "That is great!", "Shall we go?"]
    c2 = SentenceChunker()
    first = c2.push("Sure, I can help you with that order, just give me a moment to look it up")
    assert first and first[0].endswith(",")  # the first chunk may end at a comma (lower latency)
    assert SentenceChunker().push("a" * 300)  # overlong text is still cut


async def test_scripted_asr_and_tone_tts() -> None:
    asr = ScriptedASR(["one two three", "four"])
    s = asr.stream()
    s.push(np.zeros(16000, np.int16))
    assert (await s.partial()) == "one two three" and (await s.finalize()) == "one two three"
    assert (await asr.stream().finalize()) == "four"
    tts = ToneTTS(16000, ms_per_char=10)
    audio = np.concatenate([c async for c in tts.synthesize("**Hello** world")])
    assert len(audio) == int(16000 * len("Hello world") * 0.01)
    assert speakable("- **Bold** [link](http://x)") == "Bold link"
    assert common_prefix(["a", "b,", "c"], ["A", "b", "d"]) == ["A", "b"]


async def test_tools_validate_and_run() -> None:
    events: list[dict[str, Any]] = []
    ended: list[str] = []
    ctx = ToolContext("s", events.append, ended.append)
    assert validate(BUILTIN["order_status"].input_schema, {}) == ["missing required field 'order_id'"]
    assert validate(BUILTIN["transfer_to_human"].input_schema, {"department": "hr"})
    out, err = await BUILTIN["order_status"].run({"order_id": "a-100"}, ctx)
    assert not err and "shipped" in out
    out, err = await BUILTIN["order_status"].run({"order_id": 5}, ctx)
    assert err and "must be string" in out
    await BUILTIN["end_call"].run({}, ctx)
    await BUILTIN["transfer_to_human"].run({"department": "billing"}, ctx)
    assert ended and events == [{"type": "transfer", "department": "billing"}]
    assert "UTC" in (await BUILTIN["get_time"].run({}, ctx))[0]
    with pytest.raises(ValueError, match="unknown tools"):
        resolve_tools(["nope"])


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def test_claude_llm_streams_with_voice_settings() -> None:
    app = FastAPI()
    seen: list[dict[str, Any]] = []

    @app.post("/v1/messages")
    async def messages(request: Request) -> Any:
        seen.append({"body": await request.json(), "headers": dict(request.headers)})

        async def gen() -> Any:
            yield _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "m",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-opus-5-5",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                },
            )
            yield _sse(
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            )
            for piece in ["It is ", "noon."]:
                yield _sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": piece}},
                )
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
            yield _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 4},
                },
            )
            yield _sse("message_stop", {"type": "message_stop"})

        return StreamingResponse(gen(), media_type="text/event-stream")

    client = anthropic.AsyncAnthropic(
        api_key="k",
        base_url="http://mock",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=app)),
    )
    llm = ClaudeLLM(client=client, fast_mode=True)
    events = [
        e
        async for e in llm.stream(
            "Be brief.", [{"role": "user", "content": "time?"}], [BUILTIN["get_time"].definition()]
        )
    ]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["It is ", "noon."]
    done = events[-1]
    assert isinstance(done, Completed) and done.content == [{"type": "text", "text": "It is noon."}]
    body = seen[0]["body"]
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "low"}
    assert body["speed"] == "fast" and body["fallbacks"] == "default"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"} and body["cache_control"] == {
        "type": "ephemeral"
    }
    assert body["tools"][0]["eager_input_streaming"] is True
    assert "temperature" not in body and "tool_choice" not in body
    assert "server-side-fallback" in seen[0]["headers"]["anthropic-beta"]


async def test_deepgram_stream_against_fake_server() -> None:
    import websockets

    got: dict[str, Any] = {"audio": 0, "auth": None}

    async def handler(ws: Any) -> None:
        got["auth"] = ws.request.headers.get("Authorization")
        async for msg in ws:
            if isinstance(msg, bytes):
                got["audio"] += len(msg)
                await ws.send(
                    json.dumps(
                        {
                            "type": "Results",
                            "is_final": False,
                            "channel": {"alternatives": [{"transcript": "where is"}]},
                        }
                    )
                )
            elif json.loads(msg)["type"] == "Finalize":
                await ws.send(
                    json.dumps(
                        {
                            "type": "Results",
                            "is_final": True,
                            "from_finalize": True,
                            "channel": {"alternatives": [{"transcript": "where is my order"}]},
                        }
                    )
                )

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        asr = DeepgramASR("dg-key", url=f"ws://127.0.0.1:{port}/v1/listen")
        s = asr.stream()
        s.push(np.zeros(3200, np.int16))
        await asyncio.sleep(0.2)
        assert await s.partial() == "where is"
        assert await s.finalize() == "where is my order"
        await s.aclose()
    assert got["audio"] == 6400 and got["auth"] == "Token dg-key"
