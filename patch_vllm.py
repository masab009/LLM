"""
patch_vllm.py — NVML driver/library mismatch workaround for vLLM.

When the NVML library version doesn't match the kernel driver (e.g. after a
driver update without a reboot), vLLM's cuda_platform_plugin() throws an NVML
error and falls back to UnspecifiedPlatform, causing a crash at startup.

This script patches the installed vllm package to fall back to torch.cuda when
NVML fails.  It is idempotent — safe to run multiple times.

run_server.sh executes this before launching uvicorn so the fix is applied
automatically on every device/reinstall without touching venv files by hand.
"""

import importlib.util
import sys
from pathlib import Path

MARKER = "# NVML_TORCH_FALLBACK_PATCH_APPLIED"

def find_platforms_init() -> Path:
    spec = importlib.util.find_spec("vllm.platforms")
    if spec is None or spec.origin is None:
        raise RuntimeError("vllm.platforms not found — is vllm installed?")
    return Path(spec.origin)


PATCH = '''\
        if cuda_is_jetson():
            logger.debug("Confirmed CUDA platform is available on Jetson.")
            is_cuda = True
        else:
            # NVML_TORCH_FALLBACK: driver/library version mismatch workaround.
            # NVML can fail even when CUDA itself is working (e.g. after a driver
            # update without a reboot).  Fall back to torch.cuda as authoritative.
            try:
                import torch as _t
                if _t.cuda.is_available() and _t.cuda.device_count() > 0:
                    logger.debug(
                        "NVML unavailable but torch.cuda confirms %d GPU(s) — "
                        "treating as CUDA platform.",
                        _t.cuda.device_count(),
                    )
                    is_cuda = True
                else:
                    logger.debug("CUDA platform is not available because: %s", str(e))
            except Exception:
                logger.debug("CUDA platform is not available because: %s", str(e))
'''

ORIGINAL = '''\
        if cuda_is_jetson():
            logger.debug("Confirmed CUDA platform is available on Jetson.")
            is_cuda = True
        else:
            logger.debug("CUDA platform is not available because: %s", str(e))
'''


def main():
    target = find_platforms_init()
    text = target.read_text(encoding="utf-8")

    if MARKER in text:
        print(f"[patch_vllm] Already patched: {target}")
        return

    if ORIGINAL not in text:
        print(f"[patch_vllm] WARNING: expected block not found in {target}")
        print("[patch_vllm] vLLM version may have changed — patch skipped.")
        return

    patched = text.replace(ORIGINAL, PATCH, 1) + f"\n{MARKER}\n"
    target.write_text(patched, encoding="utf-8")
    print(f"[patch_vllm] Patched {target} — NVML torch.cuda fallback applied.")


if __name__ == "__main__":
    main()
