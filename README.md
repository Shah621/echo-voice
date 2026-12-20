# echo-voice

**A real-time voice agent platform.** Callers reach an agent from a browser (WebSocket or WebRTC) or a phone number
(Twilio). They talk naturally, can interrupt it, and it answers in well under the time of a normal conversational
pause.

```text
caller ─► VAD (Silero) ─► streaming ASR ─► semantic end-of-turn ─► Claude (streaming, tools) ─► clause chunks ─► streaming TTS ─► caller
            ▲                    │ prefetch          │ speculative LLM+TTS during the pause                  │
            └────────── barge-in: stop audio, cancel generation, keep only the words the caller heard ◄──────┘
```

## Highlights

| | |
|---|---|
| **Turn-taking** | Silero VAD v6 streamed per 32 ms window (equal to the batched reference); endpointing that adapts to the transcript (P(end of turn) from linguistic cues or a small LM): 250 ms for finished turns, up to 1.4 s for unfinished ones |
| **Latency** | ASR final decode prefetched during the pause; **speculative LLM + TTS** started before the turn is confirmed and released on a transcript match; clause-level streaming TTS; per-turn timeline of every stage, as Prometheus histograms and a client event |
| **Barge-in** | Interrupts after 300 ms of caller speech (optionally confirmed by a non-backchannel word); flushes client and Twilio buffers; the history records **only what the caller heard**, append-only so Claude's thinking blocks stay valid |
| **LLM** | Claude Opus 5.5 via the official SDK: streaming, adaptive thinking at low effort, optional fast mode, prompt caching, refusal fallback, tools with validated inputs, filler phrases while tools run |
| **Speech engines** | faster-whisper (LocalAgreement-stabilised partials), Deepgram streaming, Piper TTS; scripted and tone engines for offline testing |
| **Transports** | WebSocket (paced PCM), WebRTC (aiortc, Opus, data channel), Twilio Media Streams (G.711 mu-law in NumPy, signature-validated webhooks) |
| **Benchmarks** | Simulated callers measure client-side voice-to-voice latency and barge-in reaction time under concurrency; turn-detector evaluation on labelled pauses |
| **Ops** | Browser client, session API, Prometheus + Grafana + alerts, Docker, CI including a real Piper → Whisper round trip |

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make setup && make test && make smoke    # no models, no API key: offline agent, real server, simulated callers
```

Talk to it:

```bash
make models AGENT=concierge              # Whisper small.en + Piper voice
ant auth login                           # or: export ANTHROPIC_API_KEY=...
make dev AGENT=concierge                 # open http://localhost:8700, click "Start talking"
```

If Claude Code warns that its own `/login` is expiring, run `/login` first, otherwise Claude Code can switch to this
sign-in and bill your Console account. `make dev AGENT=offline` runs the plumbing without models or keys.

Measure it against a running server:

```bash
make bench AGENT=concierge               # simulated callers -> reports/bench-concierge.json
make eval-turns                          # end-of-turn detectors on labelled pauses
```

Phone numbers: see [docs/operations.md](docs/operations.md#phone-numbers-twilio).

## Agents

`configs/agents/*.yaml`: system prompt, greeting, tools, engines, turn-taking and barge-in settings.

| agent | ASR | LLM | TTS |
|---|---|---|---|
| `concierge` | Whisper small.en (CPU int8) | Claude Opus 5.5, low effort | Piper |
| `fast` | Deepgram nova-3 streaming | Claude Opus 5.5, fast mode | Piper |
| `offline` | scripted | scripted | tone |

## What is verified

* **33 tests (~30 s):**
  * μ-law bit-exact over all 65,536 inputs;
  * streaming Silero equals the batched reference;
  * session scenarios: adaptive endpointing, mid-turn pauses, barge-in with heard-text truncation and history
    notes, backchannel filtering, tool rounds, speculative hits, empty transcripts, `end_call`;
  * the Claude request shape via the real SDK against a mock API;
  * Deepgram against a fake server;
  * the WebSocket server end to end, the Twilio webhook signature check and media stream (including `clear` on
    barge-in), and a real WebRTC offer/answer between two aiortc peers;
  * simulated callers over a real socket.
* **`make smoke`:** a real server process and concurrent simulated callers.
* **CI only:** a real Piper-speaks / Whisper-transcribes round trip, and the Docker build.
* **Not run here:** real speech models, Claude calls and phone calls. No latency numbers are claimed; `make bench`
  produces them on your hardware.

## Docs

[Architecture](docs/architecture.md) · [Operations](docs/operations.md)

## License

MIT
