# Architecture

```mermaid
flowchart LR
    subgraph Transports
      WS[WebSocket<br/>PCM16, paced] & RTC[WebRTC<br/>aiortc, Opus, data channel] & TW[Twilio Media Streams<br/>8 kHz mu-law]
    end
    subgraph Session["VoiceSession (one per call)"]
      RS[resample to 16 kHz] --> VAD[Silero VAD<br/>32 ms windows] --> ASR[streaming ASR<br/>partials + prefetched final]
      ASR --> TD[turn detector<br/>P(end of turn)] --> EP{adaptive<br/>endpoint}
      EP -->|turn ends| LLM[Claude, streaming + tools] --> CH[clause chunker] --> TTS[streaming TTS] --> PO[Playout<br/>tracks heard text]
      EP -. pause .-> SPEC[speculative LLM+TTS<br/>held back]
      VAD -. speech while agent talks .-> BI[barge-in] -.-> PO
    end
    Transports --> RS
    PO --> Transports
```

## Turn-taking

**VAD.** Silero VAD v6 (ONNX) runs on every 32 ms window as a stream, carrying its LSTM state and 64 samples of
context (tested equal to the batched reference). Hysteresis: speech starts above 0.5 for 96 ms; it continues until
the probability falls below 0.35. A 320 ms pre-roll keeps the first phoneme.

**End of turn.** On a pause (160 ms of silence) the session:
1. starts the final ASR decode (prefetch), which overlaps the wait;
2. scores P(end of turn) from the transcript so far;
3. sets the silence needed: `max - p·(max - min)` (default 250-1400 ms).

So "What time is it?" ends after ~0.3 s of silence, while "I'd like to book a flight to…" waits up to 1.4 s.
Detectors:
* `heuristic`: trailing conjunctions/prepositions/fillers, punctuation, question openers;
* `lm`: probability of the end-of-turn token from a small instruct LM (the method of LiveKit's turn
  detector);
* `silence`: fixed.

`echo-voice eval-turns` scores them on labelled pauses (AUC, wait after complete turns, cut-off rate).

**Speculative generation.** If P ≥ 0.5 at the pause, the LLM and TTS start immediately on the current transcript,
with output held back. If the turn ends with the same transcript, the held response is released (its time to first
audio is already spent); if the user keeps talking or the final transcript differs, it is discarded. The outcome is
counted in `echo_speculative_total{outcome}`.

## Barge-in

While the agent is talking, speech longer than `barge_in.min_speech_ms` (default 300 ms) interrupts it. With
`confirm_words: 1`, the ASR must also have recognised a word that is not a backchannel ("uh-huh", "yeah"), which
avoids interruptions from noise, echo and agreement sounds.

On interruption, the session:
* drops all queued audio (Twilio gets a `clear`, browsers an `interrupt` event to flush their buffer);
* cancels the LLM and TTS;
* computes what the caller **actually heard**: fully played sentences, plus the proportional share of the
  sentence in progress, minus the frames still in the transport's buffer.

History stays append-only:
* a reply cut off mid-generation is stored as the heard text only;
* a reply that was complete but not fully heard keeps its original content blocks (thinking blocks must be
  passed back unchanged), and the user's next message starts with a note saying what they actually heard.

## LLM

Claude (Opus 5.5 by default) through the official SDK, configured for voice:
* streaming, with the reply cut into clauses as they arrive;
* adaptive thinking at `low` effort (Claude Opus 5.5 always thinks; effort is the depth knob);
* optional fast mode (`speed: "fast"`, faster output at premium pricing);
* a cached system prompt and tool list;
* the server-side refusal fallback;
* client tools with eager input streaming, validated before running.

Tool calls and their results are committed to history together. A slow tool triggers a filler phrase ("Let me
check that.") if nothing has been said yet.

## Latency budget

Every turn records a timeline. The client receives a `metrics` event per turn and Prometheus aggregates the
stages:

| stage | from -> to | typical target |
|---|---|---|
| endpointing | user's last voiced frame -> end of turn decided | 250-500 ms for complete turns |
| asr_final | end of turn -> final transcript | ~0 (prefetched) |
| llm_ttft | request -> first token | 300-700 ms |
| first_chunk | request -> first speakable clause | + a few tokens |
| tts_ttfb | first clause -> first audio | 50-150 ms (Piper on CPU) |
| **voice_to_voice** | user's last voiced frame -> first agent audio sent | < 1 s goal |

`echo-voice bench` measures voice-to-voice latency and barge-in reaction time **from the client side**: simulated
callers stream audio in real time over the WebSocket, alongside the server's own stage timings.

## Transports

| transport | audio in | audio out | events | notes |
|---|---|---|---|---|
| WebSocket `/ws` | PCM16 any rate | PCM16, paced, 100 ms lead | JSON text frames | browser AudioWorklet client in `/` |
| WebRTC `/webrtc/offer` | Opus (aiortc) | 48 kHz track, 60 ms lead | data channel `events` | browser AEC + jitter buffer |
| Twilio `/telephony/twilio/*` | 8 kHz mu-law | 8 kHz mu-law, 200 ms lead | `clear` on barge-in | signature-validated webhook |

The G.711 mu-law codec is implemented in NumPy (bit-exact with the reference over all 65,536 inputs), since
Python 3.13 removed `audioop`.
