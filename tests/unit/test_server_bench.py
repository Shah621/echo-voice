from __future__ import annotations

import asyncio
import base64
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

from echo.audio.codecs import ulaw_encode
from echo.bench.caller import load_test
from echo.bench.synth import silence, speech
from echo.bench.turns import evaluate, load_items
from echo.config import Settings
from echo.engines.turn import HeuristicDetector, SilenceDetector
from echo.server.app import create_app
from echo.telephony.twilio import twilio_signature, twiml
from tests.conftest import offline_engines

ROOT = Path(__file__).resolve().parents[2]


def app_with(**settings: Any) -> Any:
    s = Settings(agents_dir=str(ROOT / "configs/agents"), default_agent="offline", **settings)
    return create_app(
        s,
        engines={
            "test": offline_engines(["what time is it?"], greeting="Hello."),
            "phone": offline_engines(["hi"], greeting="Thanks for calling. " * 15),  # long enough to talk over
        },
    )


def test_websocket_session_end_to_end() -> None:
    with TestClient(app_with()) as c:
        assert c.get("/api/agents").json()["agents"] == ["concierge", "fast", "offline", "phone", "test"]
        assert "echo-voice" in c.get("/").text and "registerProcessor" in c.get("/ui/worklet.js").text
        with c.websocket_connect("/ws") as ws:
            ws.send_text(
                json.dumps({"type": "start", "agent": "test", "input_sample_rate": 16000, "output_sample_rate": 24000})
            )
            assert json.loads(ws.receive_text())["type"] == "session"
            audio = [silence(0.3), speech(0.8), silence(1.5)]
            for chunk in audio:
                for i in range(0, len(chunk), 320):
                    ws.send_bytes(chunk[i : i + 320].astype("<i2").tobytes())
                    time.sleep(0.004)
            seen: set[str] = set()
            got_audio = 0
            deadline = time.time() + 15
            while time.time() < deadline and "metrics" not in seen:
                msg = ws.receive()
                if msg.get("bytes"):
                    got_audio += len(msg["bytes"])
                elif msg.get("text"):
                    seen.add(json.loads(msg["text"])["type"])
            assert {"state", "transcript", "agent_text", "metrics"} <= seen and got_audio > 0
            ws.send_text(json.dumps({"type": "stop"}))
        for _ in range(40):  # the server tears the session down asynchronously after the socket closes
            recent = c.get("/api/sessions").json()["recent"]
            if recent:
                break
            time.sleep(0.05)
        assert recent and recent[0]["turns"]
        assert "echo_stage_seconds" in c.get("/metrics").text


def test_websocket_auth_and_unknown_agent() -> None:
    with TestClient(app_with(api_token="secret")) as c, c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "token": "wrong"}))
        assert "invalid token" in ws.receive_text()
    with TestClient(app_with()) as c, c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "agent": "missing"}))
        assert "missing" in json.loads(ws.receive_text())["message"]


def test_twilio_webhook_and_media_stream() -> None:
    xml = twiml("wss://x/telephony/twilio/stream", "a&b")
    assert '<Stream url="wss://x/telephony/twilio/stream">' in xml and 'value="a&amp;b"' in xml
    app = app_with(twilio_auth_token="tok", public_url="https://voice.example.com")
    with TestClient(app) as c:
        form = {"CallSid": "CA1", "From": "+15550001"}
        assert c.post("/telephony/twilio/voice", data=form).status_code == 403
        sig = twilio_signature("tok", "https://voice.example.com/telephony/twilio/voice", form)
        r = c.post("/telephony/twilio/voice", data=form, headers={"X-Twilio-Signature": sig})
        assert r.status_code == 200 and "wss://voice.example.com/telephony/twilio/stream" in r.text
        with c.websocket_connect("/telephony/twilio/stream") as ws:
            ws.send_text(json.dumps({"event": "connected"}))
            ws.send_text(
                json.dumps(
                    {
                        "event": "start",
                        "start": {"streamSid": "MZ1", "callSid": "CA1", "customParameters": {"agent": "phone"}},
                    }
                )
            )
            media = 0
            while media < 5:  # the greeting arrives as 20 ms mu-law frames
                msg = json.loads(ws.receive_text())
                if msg["event"] == "media":
                    assert msg["streamSid"] == "MZ1" and len(base64.b64decode(msg["media"]["payload"])) == 160
                    media += 1
            pcm = speech(0.6, rate=8000)  # the caller talks over the greeting: barge-in sends "clear"
            for i in range(0, len(pcm), 160):
                ws.send_text(
                    json.dumps(
                        {
                            "event": "media",
                            "media": {"payload": base64.b64encode(ulaw_encode(pcm[i : i + 160])).decode()},
                        }
                    )
                )
                time.sleep(0.005)
            events = set()
            while "clear" not in events:
                events.add(json.loads(ws.receive_text())["event"])
            ws.send_text(json.dumps({"event": "stop"}))


async def test_turn_eval_report() -> None:
    items = load_items(ROOT / "configs/turn_eval.jsonl")
    h = await evaluate(HeuristicDetector(), items)
    s = await evaluate(SilenceDetector(), items)
    assert h["auc"] > 0.85 and s["auc"] == 0.5
    assert h["mean_wait_after_complete_ms"] < s["mean_wait_after_complete_ms"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_simulated_callers_over_real_websocket() -> None:
    port = _free_port()
    app = app_with()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        report = asyncio.run(load_test(f"ws://127.0.0.1:{port}/ws", calls=2, concurrency=2, turns=2, agent="test"))
    finally:
        server.should_exit = True
        thread.join(5)
    assert report["failed"] == 0 and not report["errors"]
    assert report["voice_to_voice_ms (client)"]["n"] >= 3
    assert report["barge_in_reaction_ms (client)"]["n"] >= 1
    assert "endpointing_ms" in report["server_stages_ms"]


async def test_webrtc_offer_answer_and_events() -> None:
    pytest.importorskip("aiortc")
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from aiortc.mediastreams import AudioStreamTrack

    from echo.server.app import AppState
    from echo.transports.webrtc import handle_offer

    state = AppState(Settings(), {"test": offline_engines(["hello?"], greeting="Hello from WebRTC.")})
    client = RTCPeerConnection()
    events: list[dict[str, Any]] = []
    dc = client.createDataChannel("events")
    dc.on("message", lambda m: events.append(json.loads(m)))
    client.addTrack(AudioStreamTrack())
    received: list[Any] = []
    pullers: list[Any] = []

    @client.on("track")
    def on_track(track: Any) -> None:
        async def pull() -> None:
            while True:
                received.append(await track.recv())

        pullers.append(asyncio.ensure_future(pull()))

    await client.setLocalDescription(await client.createOffer())
    answer = await handle_offer(
        {"sdp": client.localDescription.sdp, "type": client.localDescription.type}, state, "test"
    )
    await client.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
    for _ in range(100):
        if events and len(received) > 10:
            break
        await asyncio.sleep(0.1)
    assert any(e["type"] == "state" for e in events) and len(received) > 10
    assert received[0].sample_rate == 48000
    await client.close()
