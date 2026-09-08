#!/usr/bin/env python3
"""Run the production metadata extractors against AUDIO instead of a transcript.

Imports the real prompt/schema objects from prompts.prompts so this can never
drift from what app/llm/metadata_extractor.py sends. The payload is identical
to llm_client.call_llm() except the user turn carries audio instead of text.

  ./test_audio_metadata.py                      # record 5s, run all 6 extractors
  ./test_audio_metadata.py -d 8                 # record 8s
  ./test_audio_metadata.py -f query.wav         # use an existing file
  ./test_audio_metadata.py --field tags         # just one extractor
  ./test_audio_metadata.py --combined           # all fields in ONE call
  ./test_audio_metadata.py --text "کوئی غمگین گانا"   # text baseline, for A/B

Stdlib only, so it runs under any python3 (backend venv or the LLM venv).
"""
import argparse
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from prompts.prompts import (  # noqa: E402
    SONG_NAME_EXTRACTOR_SYSTEM_PROMPT, SONG_NAME_EXTRACTOR_OUTPUT_SCHEMA,
    SINGER_EXTRACTOR_SYSTEM_PROMPT, SINGER_EXTRACTOR_OUTPUT_SCHEMA,
    GENRE_EXTRACTOR_SYSTEM_PROMPT, GENRE_EXTRACTOR_OUTPUT_SCHEMA,
    TAGS_EXTRACTOR_SYSTEM_PROMPT, TAGS_EXTRACTOR_OUTPUT_SCHEMA,
    EMOTIONS_EXTRACTOR_SYSTEM_PROMPT, EMOTIONS_EXTRACTOR_OUTPUT_SCHEMA,
    DECADE_EXTRACTOR_SYSTEM_PROMPT, DECADE_EXTRACTOR_OUTPUT_SCHEMA,
)

LLM_SERVER_URL = "http://localhost:8002/generate"
TIMEOUT = 180.0

# field -> (system prompt, guided json schema)  — exactly what metadata_extractor sends
EXTRACTORS = {
    "song_name": (SONG_NAME_EXTRACTOR_SYSTEM_PROMPT, SONG_NAME_EXTRACTOR_OUTPUT_SCHEMA),
    "singer":    (SINGER_EXTRACTOR_SYSTEM_PROMPT,    SINGER_EXTRACTOR_OUTPUT_SCHEMA),
    "genre":     (GENRE_EXTRACTOR_SYSTEM_PROMPT,     GENRE_EXTRACTOR_OUTPUT_SCHEMA),
    "tags":      (TAGS_EXTRACTOR_SYSTEM_PROMPT,      TAGS_EXTRACTOR_OUTPUT_SCHEMA),
    "emotions":  (EMOTIONS_EXTRACTOR_SYSTEM_PROMPT,  EMOTIONS_EXTRACTOR_OUTPUT_SCHEMA),
    "decade":    (DECADE_EXTRACTOR_SYSTEM_PROMPT,    DECADE_EXTRACTOR_OUTPUT_SCHEMA),
}

# The production prompts all say "The user will write in Urdu" — with audio the
# user *speaks*, so the user turn points the model at the clip. Override with -p.
DEFAULT_AUDIO_PROMPT = "The user's message is the attached audio clip. Listen to it, then follow your instructions."


def record(seconds: int, path: Path) -> None:
    print(f"▶  Recording {seconds}s (16 kHz mono)...", file=sys.stderr)
    subprocess.run(
        ["arecord", "-q", "-f", "S16_LE", "-c1", "-r16000", "-d", str(seconds), "-t", "wav", str(path)],
        check=True,
    )
    print(f"✓  Recorded {path.stat().st_size // 1024} KB", file=sys.stderr)


def post(payload: dict) -> tuple[str | None, float]:
    """POST to /generate. Returns (raw output text or None, elapsed seconds)."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        LLM_SERVER_URL, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            data = json.loads(resp.read())
        return data["results"][0]["outputs"][0]["text"], time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        print(f"✗  HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}", file=sys.stderr)
    except Exception as e:
        print(f"✗  {type(e).__name__}: {e}", file=sys.stderr)
    return None, time.perf_counter() - t0


def run_field(field: str, user_text: str, audio_b64: str | None) -> tuple[str, object, float]:
    system, schema = EXTRACTORS[field]
    payload = {
        "prompts": user_text,
        "system": system,
        "max_tokens": 512,
        "temperature": 0.1,
        "stream": False,
        "guided_json_schema": schema,
    }
    if audio_b64:
        payload["audio_b64"] = audio_b64
        payload["chat"] = True

    raw, elapsed = post(payload)
    fallback = [] if field in ("tags", "emotions") else None
    if not raw:
        return field, fallback, elapsed
    try:
        return field, json.loads(raw).get(field, fallback), elapsed
    except json.JSONDecodeError:
        print(f"✗  {field}: non-JSON output {raw!r}", file=sys.stderr)
        return field, fallback, elapsed


def combined_schema() -> dict:
    """Merge the six schemas into one object so audio is encoded only once."""
    props, required = {}, []
    for field, (_, schema) in EXTRACTORS.items():
        props[field] = schema["properties"][field]
        required.append(field)
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def combined_system() -> str:
    """Concatenate the six system prompts under one instruction header."""
    parts = [
        "You extract structured song-request metadata from a Pakistani music service user.",
        "Below are six independent extraction tasks. Apply each one and return a SINGLE JSON",
        "object containing all six keys: song_name, singer, genre, tags, emotions, decade.",
        "Each task's rules apply ONLY to its own key.",
    ]
    for field, (system, _) in EXTRACTORS.items():
        parts.append(f"\n{'=' * 70}\nTASK — {field}\n{'=' * 70}\n{system}")
    return "\n".join(parts)


def run_multi(user_text: str, audio_b64: str | None, only: str | None = None) -> tuple[dict, float]:
    """Mode 1 — one request per extractor, exactly as metadata_extractor.py does."""
    fields = [only] if only else list(EXTRACTORS)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(fields)) as pool:
        results = list(pool.map(lambda f: run_field(f, user_text, audio_b64), fields))
    total = time.perf_counter() - t0

    print("\n  MULTI-REQUEST (one call per field)", file=sys.stderr)
    for field, _, elapsed in results:
        print(f"    {field:<10} {elapsed:6.2f}s", file=sys.stderr)
    print(f"    {'wall':<10} {total:6.2f}s", file=sys.stderr)
    return {field: value for field, value, _ in results}, total


def run_combined(user_text: str, audio_b64: str | None) -> tuple[dict, float]:
    """Mode 2 — all six tasks in one system prompt, one request, one audio encode."""
    try:
        with urllib.request.urlopen(LLM_SERVER_URL.replace("/generate", "/health"), timeout=10) as r:
            max_len = json.loads(r.read()).get("max_model_len", 0)
        if max_len and max_len < 8500:
            print(
                f"⚠  combined needs ~8.2k prompt tokens but server MAX_MODEL_LEN={max_len}.\n"
                f"   Raise MAX_MODEL_LEN in LLM/.env and restart.",
                file=sys.stderr,
            )
    except Exception:
        pass

    payload = {
        "prompts": user_text,
        "system": combined_system(),
        "max_tokens": 1024,
        "temperature": 0.1,
        "stream": False,
        "guided_json_schema": combined_schema(),
    }
    if audio_b64:
        payload["audio_b64"] = audio_b64
        payload["chat"] = True

    raw, elapsed = post(payload)
    print("\n  COMBINED (single system prompt)", file=sys.stderr)
    print(f"    {'wall':<10} {elapsed:6.2f}s", file=sys.stderr)
    if not raw:
        return {}, elapsed
    try:
        return json.loads(raw), elapsed
    except json.JSONDecodeError:
        print(f"✗  combined: non-JSON output {raw[:200]!r}", file=sys.stderr)
        return {}, elapsed


def print_comparison(multi: dict, multi_s: float, comb: dict, comb_s: float) -> None:
    def fmt(v):
        if isinstance(v, list):
            return "[]" if not v else ", ".join(str(x) for x in v)
        return "null" if v is None else str(v)

    rows = [(f, fmt(multi.get(f)), fmt(comb.get(f))) for f in EXTRACTORS]
    w0 = max(len(r[0]) for r in rows) + 2
    w1 = max([len(r[1]) for r in rows] + [len("MULTI-REQUEST")]) + 2
    w2 = max([len(r[2]) for r in rows] + [len("COMBINED")]) + 2

    print(f"\n{'field':<{w0}}{'MULTI-REQUEST':<{w1}}{'COMBINED':<{w2}}same?")
    print("-" * (w0 + w1 + w2 + 5))
    for field, a, b in rows:
        print(f"{field:<{w0}}{a:<{w1}}{b:<{w2}}{'✓' if a == b else '✗'}")
    agree = sum(1 for _, a, b in rows if a == b)
    print("-" * (w0 + w1 + w2 + 5))
    print(f"{'agreement':<{w0}}{agree}/{len(rows)} fields")
    print(f"{'wall time':<{w0}}{multi_s:.2f}s{'':<{w1 - 6}}{comb_s:.2f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--duration", type=int, default=5, help="seconds to record (default 5)")
    ap.add_argument("-f", "--file", help="use an existing audio file instead of recording")
    ap.add_argument("-p", "--prompt", default=DEFAULT_AUDIO_PROMPT, help="text half of the user turn")
    ap.add_argument("--field", choices=list(EXTRACTORS), help="run only this extractor")
    ap.add_argument("--combined", action="store_true", help="all six fields in one call")
    ap.add_argument("--both", action="store_true", help="run BOTH modes on the same clip and compare")
    ap.add_argument("--text", help="send this transcript as TEXT ONLY (current production path)")
    args = ap.parse_args()

    audio_b64 = None
    user_text = args.prompt

    if args.text:
        user_text = args.text
        print(f"▶  TEXT mode (no audio): {args.text!r}", file=sys.stderr)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(args.file) if args.file else Path(tmp) / "clip.wav"
            if not args.file:
                record(args.duration, wav)
            if not wav.exists():
                print(f"✗  no such file: {wav}", file=sys.stderr)
                return 1
            audio_b64 = base64.b64encode(wav.read_bytes()).decode("ascii")
        print(f"▶  AUDIO mode ({len(audio_b64) // 1024} KB base64)", file=sys.stderr)

    if args.both:
        multi, multi_s = run_multi(user_text, audio_b64)
        comb, comb_s = run_combined(user_text, audio_b64)
        print_comparison(multi, multi_s, comb, comb_s)
        return 0

    if args.combined:
        metadata, _ = run_combined(user_text, audio_b64)
        if not metadata:
            return 1
    else:
        metadata, _ = run_multi(user_text, audio_b64, only=args.field)

    print()
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
