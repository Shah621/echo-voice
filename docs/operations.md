# Operations

## Running

```bash
make setup                     # local models + WebRTC extras
make models AGENT=concierge    # Whisper small.en + Piper voice (~0.6 GB)
ant auth login                 # or set ANTHROPIC_API_KEY
make dev AGENT=concierge       # open http://localhost:8700
```

If Claude Code warns that its own `/login` is expiring, run `/login` first, otherwise Claude Code can switch to
this sign-in and bill your Console account. Inside containers set `ANTHROPIC_API_KEY`.

Agents are YAML files in `configs/agents/`; a client picks one by name. Engines (models) load once per process
and are shared by all sessions of that agent; `--preload` loads and warms them at startup.

## Phone numbers (Twilio)

1. Expose the server over HTTPS (reverse proxy, or `ngrok http 8700` while developing) and set
   `ECHO_PUBLIC_URL=https://your-host`.
2. Set `ECHO_TWILIO_AUTH_TOKEN` so webhook signatures are validated.
3. In the Twilio console, set the number's "A call comes in" webhook to
   `POST https://your-host/telephony/twilio/voice` (add `?agent=name` to pick an agent).

## Scaling

* Sessions are independent and in-memory: scale horizontally behind a load balancer with sticky WebSockets.
  `ECHO_MAX_SESSIONS` caps sessions per process (clients get "server busy").
* CPU cost per active session is dominated by ASR. Whisper runs in a thread pool (`num_workers`); on GPUs use
  `asr: {device: cuda, compute_type: float16, model: large-v3-turbo}`. Or use Deepgram streaming
  (`configs/agents/fast.yaml`) and keep servers light.
* WebRTC needs UDP reachability: run behind a TURN server for clients behind strict NATs.

## Monitoring

`/metrics` exposes:
* `echo_stage_seconds{stage}` histograms (endpointing, asr_final, llm_ttft, first_chunk, tts_ttfb, voice_to_voice);
* sessions, turns, interruptions, speculative outcomes and errors.

`docker compose up` adds Prometheus (alert rules in `deploy/prometheus/alerts.yml`) and a Grafana dashboard.
`GET /api/sessions` lists live sessions and the per-turn timelines of recent ones.

## Tuning

| symptom | knob |
|---|---|
| agent cuts callers off | raise `turn.max_endpoint_ms`, or use `turn.provider: lm` |
| agent feels slow to answer | lower `turn.min_endpoint_ms`; keep `speculative: true`; `llm.fast_mode: true` |
| background noise interrupts the agent | `barge_in.confirm_words: 1`, raise `barge_in.min_speech_ms` |
| words lost at the start of utterances | raise `vad.pre_roll_ms` |
| Whisper too slow on CPU | `asr.model: base.en` or `distil-small.en`, or Deepgram |
