#!/usr/bin/env python3
"""Quick environment check — run before any training session.

Usage:  python src/check_env.py
"""

from __future__ import annotations

import os
import platform
import shutil
import sys


def main() -> None:
    print("=" * 62)
    print("Qwen-Persian-Poet :: environment check")
    print("=" * 62)
    print(f"python          : {platform.python_version()}")
    print(f"os              : {platform.system()} {platform.release()}")

    try:
        import torch
        print(f"torch           : {torch.__version__}")
        print(f"cuda available  : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_gb = props.total_memory / 1024**3
            print(f"gpu             : {props.name}")
            print(f"vram            : {total_gb:.1f} GB")
            print(f"bf16 supported  : {torch.cuda.is_bf16_supported()}")
            if total_gb < 14:
                print("[!] VRAM < 14GB: keep batch_size=1 and consider "
                      "load_in_4bit=True (QLoRA) despite the accuracy warning.")
        else:
            print("[!] No CUDA device visible — training will not work.")
    except Exception as exc:  # noqa: BLE001
        print(f"torch           : NOT AVAILABLE ({exc})")

    for pkg in ("transformers", "trl", "peft", "datasets", "unsloth"):
        try:
            mod = __import__(pkg)
            print(f"{pkg:<16}: {getattr(mod, '__version__', 'unknown')}")
        except Exception as exc:  # noqa: BLE001
            print(f"{pkg:<16}: NOT INSTALLED ({type(exc).__name__})")

    free = shutil.disk_usage(os.getcwd()).free / 1024**3
    print(f"disk free       : {free:.1f} GB   (model download needs ~10GB)")
    hf_token = "set" if os.environ.get("HF_TOKEN") else "not set (only needed to push to the Hub)"
    print(f"HF_TOKEN        : {hf_token}")
    print("=" * 62)


if __name__ == "__main__":
    main()
