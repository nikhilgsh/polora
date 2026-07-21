"""Minimal LoRA fine-tuning entry point.

Wraps a base causal LM with a PEFT ``LoraConfig`` (``all-linear`` targets, B=0
init), optimizes the LoRA factors with ``Polora`` — or AdamW as the baseline
(``--optimizer adamw``) — over a pre-packed Arrow dataset (built by
``prepare_data.py``), and emits one JSON line per eval. The data pipeline
(sequence packing, doc-aware masking, response-only loss) lives in ``data.py``.

Usage:
    python train.py --config configs/llama32_openmath_r256.json
    python train.py --config configs/llama32_opc_r256.json --max_steps 1000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from data import PackingCollator, PadToMaxCollator
from polora import Polora


def log_event(payload: dict) -> None:
    """Emit a JSON-line event (config / eval) to stdout."""
    print(json.dumps(payload, sort_keys=True), flush=True)


def _count_supervised_tokens(batch) -> int:
    """Number of supervised (non -100) label positions in a batch."""
    return (batch["labels"] != -100).sum().item()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Minimal PoLoRA LoRA fine-tuning loop")
    p.add_argument("--config", help="JSON file of flags (configs/*.json); CLI flags override it.")
    p.add_argument("--model_name", help="HF model id of the base LM.")
    p.add_argument("--data_dir", help="Packed Arrow cache from prepare_data.py (with train/ and eval/).")
    p.add_argument("--optimizer", choices=["polora", "adamw"], default="polora")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr_scheduler_type", default="constant",
                   help="transformers scheduler name (constant, cosine, ...).")
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--lora_r", type=int, default=256)
    p.add_argument("--lora_alpha", type=int, default=256)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--target_modules", default="all-linear")
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4,
                   help="DataLoader worker processes; 0 collates on the main process.")
    p.add_argument("--max_grad_norm", type=float, default=1.0,
                   help="Global gradient-norm clip before each optimizer step (<=0 disables).")
    p.add_argument("--max_steps", type=int, default=9000)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    return p


def resolve_args(argv=None) -> argparse.Namespace:
    """Resolve flags with precedence: defaults < --config JSON < CLI flags."""
    parser = build_parser()
    args, _ = parser.parse_known_args(argv)
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        for key in cfg:
            if not hasattr(args, key):
                parser.error(f"--config key {key!r} is not a recognized flag")
        parser.set_defaults(**cfg)
    args = parser.parse_args(argv)
    if not args.model_name:
        parser.error("--model_name is required (pass it or set it in --config)")
    if not args.data_dir:
        parser.error("--data_dir is required (pass it or set it in --config)")
    return args


@torch.no_grad()
def evaluate(model, dataloader, device) -> float:
    """Token-weighted mean held-out cross-entropy: each batch's prompt-masked
    loss (computed by the model head) is weighted by its number of supervised
    (non -100) label positions and averaged over the eval set."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in dataloader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        tokens = _count_supervised_tokens(batch)
        if tokens == 0:
            continue
        outputs = model(**batch)
        total_loss += outputs.loss.item() * tokens
        total_tokens += tokens
    model.train()
    return total_loss / max(total_tokens, 1)


def main(argv=None) -> None:
    args = resolve_args(argv)
    # Configs carry relative data/ paths; anchor to the repo dir, not the CWD.
    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.data_dir)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = args.bf16 and device.type == "cuda"
    dtype = torch.bfloat16 if use_bf16 else None

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── data: pre-packed Arrow cache (prepare_data.py) ───────────────────────
    try:
        train_dataset = load_from_disk(f"{args.data_dir}/train")
        eval_dataset = load_from_disk(f"{args.data_dir}/eval")
    except FileNotFoundError as e:
        sys.exit(f"{e}\nBuild the dataset first with prepare_data.py (see README, 'Reproduce').")
    # Mask dtype tracks the model dtype so the additive 4D mask casts cleanly inside SDPA.
    mask_dtype = torch.bfloat16 if use_bf16 else torch.float32
    train_collator = PackingCollator(
        seq_length=args.max_seq_length, mask_dtype=mask_dtype,
    )
    eval_collator = PadToMaxCollator(
        seq_length=args.max_seq_length, pad_token_id=tokenizer.pad_token_id,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=train_collator,
        pin_memory=device.type == "cuda",
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=eval_collator,
        pin_memory=device.type == "cuda",
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )

    # ── model: base LM + PEFT LoRA wrap (all-linear, B=0 init) ────────────────
    model_kwargs = {"attn_implementation": "sdpa"}
    if dtype is not None:
        model_kwargs["dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.config.use_cache = False
    target_modules = (
        "all-linear" if args.target_modules == "all-linear"
        else [m.strip() for m in args.target_modules.split(",") if m.strip()]
    )
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.to(device)

    # ── optimizer ─────────────────────────────────────────────────────────────
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "polora":
        optimizer = Polora(model, lr=args.lr, compile=args.compile)
    else:  # adamw baseline
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    scheduler = get_scheduler(
        args.lr_scheduler_type, optimizer,
        num_warmup_steps=args.warmup_steps, num_training_steps=args.max_steps,
    )

    if args.compile:
        model = torch.compile(model)

    log_event({
        "event": "config",
        "command": " ".join(sys.argv),
        "device": str(device),
        "optimizer": args.optimizer,
        "model_name": args.model_name,
        "data_dir": args.data_dir,
        "train_slots": len(train_dataset),
        "eval_samples": len(eval_dataset),
        "target_modules": args.target_modules,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "max_seq_length": args.max_seq_length,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "global_batch_size": args.batch_size * args.grad_accum_steps,
        "num_workers": args.num_workers,
        "max_grad_norm": args.max_grad_norm,
        "max_steps": args.max_steps,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "seed": args.seed,
        "bf16": use_bf16,
        "compile": args.compile,
    })

    # ── train loop: grad-accum, periodic eval ───────────────────────────────
    model.train()
    train_iter = iter(train_loader)

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            # All-masked micro-batches NaN the loss; only caches built without
            # prepare_data.py's zero-supervision drop can produce one.
            if not (batch["labels"] != -100).any():
                continue
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            outputs = model(**batch)
            (outputs.loss / args.grad_accum_steps).backward()
        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.max_steps:
            log_event({
                "event": "eval",
                "step": step,
                "eval_loss": evaluate(model, eval_loader, device),
            })


if __name__ == "__main__":
    main()
