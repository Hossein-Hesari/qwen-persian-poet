#!/usr/bin/env python3
"""Export / merge a fine-tuned LoRA adapter.

Modes (Unsloth API):
  lora        -> save adapter only (default)
  merged_16bit-> merge LoRA into the base model (for vLLM/SGLang)
  gguf        -> export GGUF (q4_k_m) for llama.cpp / Ollama
  hub         -> push adapter to the Hugging Face Hub

Examples
--------
  python src/merge_export.py --adapter outputs/qwen-persian-poet-lora
  python src/merge_export.py --adapter outputs/qwen-persian-poet-lora --mode gguf
  python src/merge_export.py --adapter outputs/qwen-persian-poet-lora \
      --mode hub --repo-id <hf-user>/qwen3.5-4b-persian-poet --token hf_***
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import MAX_SEQ_LENGTH, MODEL_ID, UNSLOTH_MODEL_ID  # noqa: E402


def load(adapter: str, model_fallback: str):
    """Load a saved adapter through Unsloth (it re-attaches the base weights)."""
    from unsloth import FastLanguageModel

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=False,
            load_in_16bit=True,
            full_finetuning=False,
        )
    except TypeError:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=False,
            dtype=None,
            full_finetuning=False,
        )
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LoRA adapter")
    parser.add_argument("--adapter", required=True, help="saved LoRA dir")
    parser.add_argument("--mode", default="lora",
                        choices=["lora", "merged_16bit", "gguf", "hub"])
    parser.add_argument("--out", default=None, help="output dir")
    parser.add_argument("--repo-id", default=None, help="HF repo for --mode hub")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--gguf-method", default="q4_k_m",
                        choices=["q4_k_m", "q8_0", "f16"])
    parser.add_argument("--fallback-model", default=UNSLOTH_MODEL_ID)
    args = parser.parse_args()

    out_dir = args.out or f"outputs/export_{args.mode}"
    model, tokenizer = load(args.adapter, args.fallback_model)

    if args.mode == "lora":
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        print(f"[done] adapter saved -> {out_dir}")

    elif args.mode == "merged_16bit":
        try:
            model.save_pretrained_merged(out_dir, tokenizer,
                                         save_method="merged_16bit")
        except TypeError:
            # older signature: (dir, tokenizer, save_method, token=...)
            model.save_pretrained_merged(out_dir, tokenizer, "merged_16bit")
        print(f"[done] merged 16-bit model -> {out_dir}")
        print("NOTE: serving this with vLLM requires a version that supports "
              "Qwen3.5 (0.16.0 does NOT — use nightly/0.17+ or SGLang).")

    elif args.mode == "gguf":
        model.save_pretrained_gguf(out_dir, tokenizer,
                                   quantization_method=args.gguf_method)
        print(f"[done] GGUF ({args.gguf_method}) -> {out_dir}")

    elif args.mode == "hub":
        if not args.repo_id:
            raise SystemExit("--repo-id is required for --mode hub")
        if not args.token:
            raise SystemExit("provide --token or set HF_TOKEN")
        try:
            model.push_to_hub_merged(args.repo_id, tokenizer,
                                     save_method="lora", token=args.token)
        except TypeError:
            model.push_to_hub_merged(args.repo_id, tokenizer, "lora",
                                     token=args.token)
        print(f"[done] pushed to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
