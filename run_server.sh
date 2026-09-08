source .venv/bin/activate
# Apply NVML driver/library mismatch patch to the installed vllm (idempotent).
python patch_vllm.py
uvicorn server:app --host 0.0.0.0 --port 8002
