#!/usr/bin/env python3
"""Unsloth LoRA fine-tuning of Qwen3.5-4B on the Persian SFT dataset.

Key facts (from Unsloth docs, Qwen3.5 guide):
  * transformers v5 is REQUIRED for Qwen3.5
  * QLoRA 4-bit is NOT recommended for Qwen3.5 (higher quantization error);
    bf16/fp16 LoRA for the 4B model needs ~10GB VRAM -> fits on free T4.
  * T4: compiling the custom Mamba/Triton kernels is slow on the first run.

Usage
-----
  python src/train_lora.py --train-file data/processed/train.jsonl
  python src/train_lora.py --max-steps 50          # smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (  # noqa: E402
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_SEQ_LENGTH,
    MODEL_ID,
    NUM_EPOCHS,
    PER_DEVICE_BATCH_SIZE,
    RANDOM_STATE,
    UNSLOTH_MODEL_ID,
)

OUTPUT_DIR = "outputs/qwen-persian-poet-lora"


def load_model_and_tokenizer(model_name: str, max_seq_length: int,
                             load_in_4bit: bool, load_in_16bit: bool):
    """Load via Unsloth with a defensive fallback for older/newer APIs."""
    from unsloth import FastLanguageModel

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            load_in_16bit=load_in_16bit,
            full_finetuning=False,
        )
    except TypeError:
        # older Unsloth releases use dtype= instead of load_in_16bit=
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            dtype=None,
            full_finetuning=False,
        )
    return model, tokenizer


def attach_lora(model):
    from unsloth import FastLanguageModel

    return FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=list(LORA_TARGET_MODULES),
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=RANDOM_STATE,
        max_seq_length=MAX_SEQ_LENGTH,
    )


def format_dataset(path: str, tokenizer, max_rows: int = 0) -> List[Dict[str, Any]]:
    """Apply the model's chat template to every record -> {"text": ...}."""
    from src.utils import read_jsonl

    def _fmt(ex: Dict[str, Any]) -> Dict[str, Any]:
        text = tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}

    rows: List[Dict[str, Any]] = []
    for i, ex in enumerate(read_jsonl(path)):
        if max_rows and i >= max_rows:
            break
        rows.append(_fmt(ex))
    print(f"[data] formatted {len(rows)} examples with the model chat template")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsloth LoRA fine-tuning")
    parser.add_argument("--train-file", default="data/processed/train.jsonl")
    parser.add_argument("--val-file", default="data/processed/val.jsonl")
    parser.add_argument("--model", default=UNSLOTH_MODEL_ID,
                        help=f"fallback: {MODEL_ID}")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="QLoRA fallback for <12GB GPUs (accuracy trade-off, see README)")
    parser.add_argument("--epochs", type=float, default=NUM_EPOCHS)
    parser.add_argument("--max-steps", type=int, default=-1,
                        help=">0 overrides epochs — perfect for smoke tests")
    parser.add_argument("--batch-size", type=int, default=PER_DEVICE_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument("--resume-from", default=None,
                        help="path to a saved LoRA adapter to continue training")
    args = parser.parse_args()

    import torch

    model_name = args.model
    if args.resume_from:
        model_name = args.resume_from
        print(f"[model] resuming from adapter: {model_name}")

    model, tokenizer = load_model_and_tokenizer(
        model_name, args.max_seq_length, args.load_in_4bit,
        load_in_16bit=not args.load_in_4bit)

    if not args.resume_from:
        model = attach_lora(model)
        trainable, total = model.get_parameters_diff() if hasattr(
            model, "get_parameters_diff") else (None, None)
        if trainable:
            print(f"[lora] trainable params: {trainable:,} / {total:,}")

    train_rows = format_dataset(args.train_file, tokenizer, args.limit_rows)
    from datasets import Dataset

    train_ds = Dataset.from_list(train_rows)
    val_ds = None
    if os.path.exists(args.val_file):
        val_ds = Dataset.from_list(format_dataset(args.val_file, tokenizer, 1000))

    bf16 = torch.cuda.is_bf16_supported()

    from trl import SFTConfig, SFTTrainer

    try:
        sft_kwargs: Dict[str, Any] = dict(
            dataset_text_field="text",
        )
        config = SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq_length,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=10,
            save_strategy="steps",
            save_steps=500,
            save_total_limit=2,
            optim="adamw_8bit",
            weight_decay=0.01,
            bf16=bf16,
            fp16=not bf16,
            output_dir=args.output_dir,
            seed=RANDOM_STATE,
            dataset_num_proc=2,
            report_to="none",
            **sft_kwargs,
        )
        trainer = SFTTrainer(
            model=model,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=tokenizer,
            args=config,
        )
    except TypeError as exc:
        print(f"[compat] SFTConfig signature mismatch ({exc}); retrying minimal config")
        config = SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            output_dir=args.output_dir,
            seed=RANDOM_STATE,
        )
        trainer = SFTTrainer(
            model=model,
            train_dataset=train_ds,
            tokenizer=tokenizer,
            args=config,
        )

    # resume from last checkpoint when present
    last_ckpt = None
    ckpts = sorted(
        (d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")),
        key=lambda d: int(d.split("-")[-1]),
    ) if os.path.isdir(args.output_dir) else []
    if ckpts:
        last_ckpt = os.path.join(args.output_dir, ckpts[-1])
        print(f"[resume] found checkpoint: {last_ckpt}")

    trainer_stats = trainer.train(resume_from_checkpoint=last_ckpt)

    print("=" * 60)
    print("TRAINING SUMMARY")
    for k, v in trainer_stats.metrics.items():
        print(f"  {k}: {v}")
    print(f"  peak GPU memory: "
          f"{torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")

    # persist adapter + tokenizer
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "train_summary.json"), "w") as fh:
        json.dump({**trainer_stats.metrics,
                   "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2)},
                  fh, indent=2, default=str)
    print(f"[saved] LoRA adapter -> {args.output_dir}")
    print("Next: python src/inference.py --adapter", args.output_dir)
    print("      python src/merge_export.py --adapter", args.output_dir)


if __name__ == "__main__":
    main()
