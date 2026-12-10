#!/usr/bin/env python3
"""Generate Persian poetry with the base model or a fine-tuned LoRA adapter.

Examples
--------
  # baseline (raw Qwen3.5-4B, no adapter)
  python src/inference.py --out results/baseline_samples.json

  # with a fine-tuned adapter
  python src/inference.py --adapter outputs/qwen-persian-poet-lora \
                          --out results/finetuned_samples.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import GENERATION_DEFAULTS, MODEL_ID  # noqa: E402
from src.utils import strip_think  # noqa: E402

DEFAULT_PROMPTS: List[Dict[str, str]] = [
    {"id": "compose_rain", "prompt": "یک شعر چهارمصراعی درباره‌ی باران در سبک شعر کلاسیک فارسی سروده کن."},
    {"id": "compose_ghazal", "prompt": "یک غزل کوتاه درباره‌ی عشق و جدایی سروده کن."},
    {"id": "recite_hafez", "prompt": "یک نمونه از شعر حافظ"},
    {"id": "recite_rumi", "prompt": "یک بیت از شعرهای مولانا بگو"},
    {"id": "explain_verse", "prompt": "معنی این بیت را توضیح بده:\nبنشین بر لب جوی و گذر عمر ببین\nکه این اسباب زود از دست تدریج برفت"},
    {"id": "rhyme_task", "prompt": "قافیه‌ی این مصراع را پیدا کن و یک مصراع هم‌قافیه بساز:\nبر سر آنم که گر ز دست برآید"},
    {"id": "style_compare", "prompt": "تفاوت سبک شعر حافظ و سعدی را در دو جمله توضیح بده."},
]


def load_text_model(adapter: str | None, model_id: str):
    """Load base model + optional LoRA adapter (transformers v5 / peft)."""
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForMultimodalLM as AutoLM
    except ImportError:  # very old/new naming differences
        from transformers import AutoModelForCausalLM as AutoLM

    processor = AutoProcessor.from_pretrained(adapter or model_id)
    load_kwargs: Dict[str, Any] = {"device_map": "auto"}
    try:
        model = AutoLM.from_pretrained(adapter or model_id,
                                       dtype="auto", **load_kwargs)
    except TypeError:
        model = AutoLM.from_pretrained(adapter or model_id,
                                       torch_dtype="auto", **load_kwargs)

    if adapter:
        # adapter dir saved by Unsloth/peft: attach on top of the base model
        if adapter != model_id:
            try:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] loading adapter via peft failed ({exc}); "
                      f"using '{adapter}' weights directly")
    model.eval()
    return model, processor


def build_inputs(processor, prompt: str, enable_thinking: bool = False):
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    try:
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
            enable_thinking=enable_thinking)
    except TypeError:
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt")
    return inputs.to(_resolve_device())


def _resolve_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def generate(model, processor, prompt: str, gen: Dict[str, Any]) -> str:
    inputs = build_inputs(processor, prompt,
                          enable_thinking=gen.get("enable_thinking", False))
    outputs = model.generate(
        **inputs,
        max_new_tokens=gen["max_new_tokens"],
        do_sample=True,
        temperature=gen["temperature"],
        top_p=gen["top_p"],
        top_k=gen["top_k"],
        repetition_penalty=gen["repetition_penalty"],
    )
    text = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:],
                            skip_special_tokens=True)
    return strip_think(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Persian poetry generation")
    parser.add_argument("--adapter", default=None, help="LoRA adapter dir (omit = baseline)")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--prompts-file", default=None,
                        help="JSON list of {'id','prompt'} (defaults to built-in battery)")
    parser.add_argument("--out", default="results/samples.json")
    parser.add_argument("--max-new-tokens", type=int, default=GENERATION_DEFAULTS["max_new_tokens"])
    parser.add_argument("--temperature", type=float, default=GENERATION_DEFAULTS["temperature"])
    parser.add_argument("--repeat", type=int, default=1, help="samples per prompt")
    args = parser.parse_args()

    prompts = DEFAULT_PROMPTS
    if args.prompts_file and os.path.exists(args.prompts_file):
        with open(args.prompts_file, "r", encoding="utf-8") as fh:
            prompts = json.load(fh)
        print(f"[prompts] loaded {len(prompts)} prompts from {args.prompts_file}")

    gen = {**GENERATION_DEFAULTS, "max_new_tokens": args.max_new_tokens,
           "temperature": args.temperature}

    print(f"[model] loading {'ADAPTER ' + args.adapter if args.adapter else 'BASE ' + args.model} ...")
    model, processor = load_text_model(args.adapter, args.model)

    results = []
    for item in prompts:
        pid, prompt = item["id"], item["prompt"]
        print(f"\n--- {pid} ---\n{prompt}\n")
        gens = []
        for _ in range(args.repeat):
            text = generate(model, processor, prompt, gen)
            print(text)
            gens.append(text)
        results.append({"id": pid, "prompt": prompt, "outputs": gens})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"mode": "finetuned" if args.adapter else "baseline",
                   "model": args.model, "adapter": args.adapter,
                   "generation": gen, "results": results},
                  fh, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
