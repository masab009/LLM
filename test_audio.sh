#!/usr/bin/env bash
# Send audio to the vLLM server's multimodal /generate path.
#
#   ./test_audio.sh                      # record 5s from the mic, describe it
#   ./test_audio.sh -d 10                # record 10s
#   ./test_audio.sh -f song.wav          # send an existing file instead
#   ./test_audio.sh -p "Transcribe this" # custom prompt
#
# Base64 is passed to jq via --rawfile, not argv: Linux caps a single argv
# string at 128 KB (MAX_ARG_STRLEN) and even a few seconds of audio exceeds it.
set -euo pipefail

HOST="${LLM_HOST:-http://localhost:8002}"
DUR=5
WAV=""
MAX_TOKENS=300
PROMPT="Listen to this audio clip and describe exactly what you hear. If someone is humming or singing, describe the melody, tempo and mood, and name the song if you recognise it."

while getopts "d:f:p:t:h" opt; do
  case "$opt" in
    d) DUR="$OPTARG" ;;
    f) WAV="$OPTARG" ;;
    p) PROMPT="$OPTARG" ;;
    t) MAX_TOKENS="$OPTARG" ;;
    h) sed -n '2,9p' "$0"; exit 0 ;;
    *) exit 2 ;;
  esac
done

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [[ -z "$WAV" ]]; then
  WAV="$TMP/clip.wav"
  echo "▶  Recording ${DUR}s (16 kHz mono)..." >&2
  arecord -q -f S16_LE -c1 -r16000 -d "$DUR" -t wav "$WAV"
  echo "✓  Recorded $(du -h "$WAV" | cut -f1)" >&2
fi

base64 -w0 "$WAV" | tr -d '\n' > "$TMP/audio.b64"

jq -n \
  --rawfile audio "$TMP/audio.b64" \
  --arg prompt "$PROMPT" \
  --argjson max_tokens "$MAX_TOKENS" \
  '{prompts: $prompt, audio_b64: $audio, chat: true, stream: false,
    max_tokens: $max_tokens, temperature: 0.3}' > "$TMP/req.json"

echo "▶  Sending $(du -h "$TMP/req.json" | cut -f1) to $HOST/generate ..." >&2

RESP="$(curl -sS -X POST "$HOST/generate" \
          -H 'Content-Type: application/json' \
          --data-binary "@$TMP/req.json")"

# Surface server-side errors instead of printing a bare "null"
if ! echo "$RESP" | jq -e '.results' >/dev/null 2>&1; then
  echo "✗  Server error:" >&2
  echo "$RESP" | jq . 2>/dev/null || echo "$RESP"
  exit 1
fi

echo "$RESP" | jq -r '.results[0].outputs[0].text'
echo "---" >&2
echo "$RESP" | jq -c '{timings, totals}' >&2
