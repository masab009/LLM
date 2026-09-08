# RBT LLM Server

A vLLM-backed inference server exposing a single streaming `/generate` endpoint over
SSE. It serves the Urdu/Roman-Urdu model used by the RBT query-by-humming backend for
metadata extraction, tagging and natural-language song search.

The consuming application lives in a separate repository:
**https://github.com/masab009/RBT** (see `backend/`).

---

## Requirements

- Linux with an NVIDIA GPU (CUDA 12.x) — vLLM has no CPU fallback here
- Python 3.10-3.12
- ~10 GB of free disk for a 4B model in bfloat16, plus GPU memory to match
- A Hugging Face token with access to the model you intend to download

## Install

```bash
git clone git@github.com:masab009/LLM.git
cd LLM

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` is a full pinned freeze, CUDA wheels included. Installing it into a
non-CUDA environment will fail — that is intentional.

## Configure

Create a `.env` in the repository root. It is gitignored; never commit it.

```ini
# Hugging Face token, used only by the download scripts
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx

# Where the model weights live on disk. This is what actually gets served.
MODEL_PATH=/media/vector/Seagate-2TB/RBT/models/gemma-4-E4B-it

# Advisory name used only to auto-detect whether a chat template applies.
# Set USE_CHAT_TEMPLATE explicitly and this stops mattering.
MODEL_NAME=google/gemma-4-E4B-it

MAX_MODEL_LEN=10240
GPU_MEM_UTIL=0.95
CPU_OFFLOAD_GB=0
USE_CHAT_TEMPLATE=true

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Every variable

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `…/models/UrduLLM-4B-Distilled` | Directory of weights to load. The one setting that must be right. |
| `MODEL_NAME` | `""` | Name only. If `USE_CHAT_TEMPLATE` is unset, the server applies a chat template when this contains `instruct` or `chat`. |
| `USE_CHAT_TEMPLATE` | unset | `true`/`false` to force chat-template formatting on or off, overriding the `MODEL_NAME` guess. A request's own `chat` field overrides both. |
| `MAX_MODEL_LEN` | `10240` | Context window. Raising it costs KV-cache memory. |
| `GPU_MEM_UTIL` | `0.95` | Fraction of VRAM vLLM may claim. Lower it if something else shares the GPU. |
| `DTYPE` | `bfloat16` | Weight dtype. |
| `TP_SIZE` / `PP_SIZE` | `1` | Tensor / pipeline parallel degree for multi-GPU. |
| `REQUEST_TIMEOUT_S` | `600` | Per-request ceiling. |
| `PORT` | `8002` | Only honoured when running `server.py` directly. |

The server runs fully offline once weights are local — `TRANSFORMERS_OFFLINE` and
`HF_HUB_OFFLINE` are forced on at startup, so no token is needed to serve.

## Download a model

```bash
source .venv/bin/activate
python download_models/download_gemma4_4b.py
```

Reads `HF_TOKEN` from `.env` and writes to the `DOWNLOAD_DIR` set at the top of the
script — edit that path for your machine. Point `MODEL_PATH` at it afterwards.

## Run

```bash
./run_server.sh
```

That activates the venv, applies the NVML patch (below), and starts uvicorn on
`0.0.0.0:8002`.

```bash
curl localhost:8002/health
```

## The NVML patch

`patch_vllm.py` runs automatically from `run_server.sh` and is idempotent.

When the installed NVML library and the running kernel driver disagree — typically
after an NVIDIA driver update with no reboot — vLLM's CUDA platform plugin raises,
silently falls back to `UnspecifiedPlatform`, and the server dies at startup with a
misleading error. The patch edits the installed `vllm.platforms` package so it falls
back to `torch.cuda` when NVML fails.

It rewrites a file inside `.venv`, so it must be re-run after any `pip install` that
reinstalls vLLM. Leaving it in `run_server.sh` handles that automatically.

## API

### `GET /health`

### `POST /generate`

```jsonc
{
  "prompts": "…",         // string or list of strings
  "max_tokens": 512,
  "temperature": 0.2,
  "top_p": 0.9,
  "n": 1,
  "stop": null,           // list of stop strings
  "chat": null,           // force chat template on/off for this request
  "system": null,         // system prompt, only used with the chat template
  "ignore_eos": null,
  "logprobs": 0,
  "stream": true
}
```

Streams SSE. A `ttft` event carries time-to-first-token in ms, then `token` events
carry incremental text.

Token text comes from vLLM's own `output.text` and is diffed against what was already
sent, rather than decoding token ids one at a time. This matters: per-id decoding
loses whitespace and mangles special tokens that straddle two chunks.

## Testing

```bash
./test_audio.sh                        # record 5s from the mic and describe it
./test_audio.sh -d 10                  # record 10s instead
./test_audio.sh -f song.wav            # send an existing file
./test_audio.sh -p "Transcribe this"   # custom prompt

python test_audio_metadata.py          # audio metadata extraction path
```

Override the target with `LLM_HOST` (default `http://localhost:8002`).

## Repository layout

```
server.py                            FastAPI + vLLM AsyncLLMEngine, SSE streaming
run_server.sh                        patch, then launch
patch_vllm.py                        NVML driver/library mismatch workaround
download_models/                     Hugging Face snapshot download helpers
test_audio.sh                        mic/file smoke test against /generate
test_audio_metadata.py               audio metadata extraction test
requirements.txt                     pinned freeze, CUDA wheels included
llm_logs/                            runtime logs
```
