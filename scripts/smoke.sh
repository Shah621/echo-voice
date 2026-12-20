#!/usr/bin/env bash
# Real server process + simulated callers over WebSocket + a Twilio webhook, using the offline agent
# (no models, no API key). About 30 seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="uv run --no-sync"
PORT=${SMOKE_PORT:-8771}
LOG=$(mktemp "${TMPDIR:-/tmp}/echo-smoke.XXXXXX")
ECHO_DEFAULT_AGENT=offline ECHO_LOG_LEVEL=WARNING ECHO_PUBLIC_URL="https://voice.example.com" \
  $RUN echo-voice serve --port "$PORT" --preload offline >"$LOG" 2>&1 & SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; rm -f "$LOG"' EXIT
for _ in $(seq 1 100); do curl -sf "localhost:$PORT/readyz" >/dev/null && break; sleep 0.2; done
curl -sf "localhost:$PORT/readyz" || { cat "$LOG"; exit 1; }
echo
echo "== Twilio webhook (TwiML)"
curl -sf -X POST "localhost:$PORT/telephony/twilio/voice" -d "CallSid=CA1" | grep -o '<Stream url="[^"]*"'
echo "== simulated callers: 4 calls x 3 turns, 2 concurrent, with barge-in"
$RUN echo-voice bench --url "ws://127.0.0.1:$PORT/ws" --calls 4 --concurrency 2 --turns 3 --agent offline --out "${LOG}.json" \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print(json.dumps({k: r[k] for k in ('failed', 'voice_to_voice_ms (client)', 'barge_in_reaction_ms (client)')}, indent=1)); sys.exit(1 if r['failed'] or r['errors'] else 0)"
curl -sf "localhost:$PORT/metrics" | grep -q 'echo_stage_seconds_bucket' && echo "== metrics ok"
rm -f "${LOG}.json"
printf '\033[1;32mSMOKE PASSED\033[0m\n'
