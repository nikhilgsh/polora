"""Tokenize an instruction-tuning corpus once and save a pre-packed Arrow cache.

This builds the packed data cache that `train.py` reads with `--data_dir`.
It tokenizes each example with the prompt/response boundary tracked (response-only
loss), then runs the offline greedy sequence-pack (dropping zero-supervision
slots) so the train side is already in packed-slot form on disk. The eval side
stays per-doc (`PadToMaxCollator` pads each doc to `max_seq_length` at batch
time). See `data.py` for the schema and the doc-aware block-diagonal mask.

Tokenization:
  - prompt:   tokenized WITH special tokens  (adds BOS)
  - response: tokenized WITHOUT special tokens
  - labels:   -100 on the prompt tokens + pad, real ids on the response tokens
  - truncation is applied to the response side; a doc whose prompt alone fills
    `max_seq_length` has 0 supervised tokens and is dropped.

Built-in dataset shortcuts (`--dataset`):
  openmath   nvidia/OpenMathInstruct-2                (math; {problem, generated_solution})
  opc        OpenCoder-LLM/opc-sft-stage2             (code; 4 sub-configs concatenated)

Examples:
    # Math, Llama-3.2 tokenizer:
    python prepare_data.py --dataset openmath \
        --model_name meta-llama/Llama-3.2-1B \
        --max_seq_length 2048 --max_train_samples 2_000_000 --max_eval_samples 1024

    # Code (OpenCoder, all 4 sub-configs concatenated):
    python prepare_data.py --dataset opc \
        --model_name meta-llama/Llama-3.2-1B \
        --max_seq_length 2048 --max_train_samples 1_000_000 --max_eval_samples 1024

    # Any other HF dataset with {instruction, output} (or {prompt, response},
    # {instruction, response}, {prompt, completion}) columns:
    python prepare_data.py \
        --dataset_name ise-uiuc/Magicoder-OSS-Instruct-75K-Instruction-Response \
        --model_name meta-llama/Llama-3.2-1B \
        --max_seq_length 2048 --max_train_samples 24_000 --max_eval_samples 512

    # Column renames (meta-math/MetaMathQA has {query, response}):
    python prepare_data.py \
        --dataset_name meta-math/MetaMathQA --column_map "query=instruction" \
        --model_name meta-llama/Llama-3.2-1B --max_seq_length 2048
"""
import argparse
import os

from datasets import (
    Dataset,
    DatasetDict,
    concatenate_datasets,
    load_dataset,
)
from transformers import AutoTokenizer

from data import pack_documents


# ─── known-dataset shortcuts ──────────────────────────────────────────────────
#
# Each entry resolves `--dataset <key>` into the load + column-map settings
# below. `--dataset_name` (+ optional `--dataset_configs`/`--column_map`)
# overrides any of these.
DATASET_SHORTCUTS = {
    # Math. OpenMathInstruct-2 ships {problem, generated_solution}; map both to
    # the standard {instruction, output} boundary.
    "openmath": dict(
        dataset_name="nvidia/OpenMathInstruct-2",
        dataset_configs=None,
        column_map="problem=instruction,generated_solution=output",
        default_tag="openmath_instruct_2",
    ),
    # Code. opc-sft-stage2 has 4 sub-configs, each with {instruction, output};
    # concatenate them, then carve an eval split.
    "opc": dict(
        dataset_name="OpenCoder-LLM/opc-sft-stage2",
        dataset_configs="educational_instruct,evol_instruct,mceval_instruct,package_instruct",
        column_map=None,
        default_tag="opc_sft_stage2_all",
    ),
}


# ─── boundary formatting + tokenization (response-only loss) ──────────────────


def format_example_with_boundary(example):
    """Return (prompt_text, response_text). The prompt is masked out of the
    loss; the response is supervised. Recognizes the common SFT schemas:
    {prompt, completion}, {instruction, response}, {prompt, response},
    {instruction, output} (+ optional {input}). Falls back to a no-prompt
    (whole-text-as-response) form for unstructured rows."""
    if "prompt" in example and "completion" in example:
        return example["prompt"].strip() + "\n", example["completion"].strip()
    if "instruction" in example and "response" in example:
        return (
            f"Instruction:\n{example['instruction']}\n\nResponse:\n",
            example["response"],
        )
    if "prompt" in example and "response" in example:
        return example["prompt"].strip() + "\n", example["response"].strip()
    if "instruction" in example and "output" in example:
        pieces = [f"Instruction:\n{example['instruction']}"]
        inp = example.get("input")
        if isinstance(inp, str) and inp.strip():
            pieces.append(f"Input:\n{inp}")
        prompt = "\n\n".join(pieces) + "\n\nResponse:\n"
        return prompt, example["output"]
    # No boundary available: the whole text is the response (no prompt mask).
    if "prompt" in example and isinstance(example["prompt"], str):
        return "", example["prompt"]
    for key in ("text", "content", "code"):
        if key in example and isinstance(example[key], str):
            return "", example[key]
    return "", "\n".join(f"{k}: {v}" for k, v in example.items() if isinstance(v, str))


def select_prefix(dataset, limit):
    if limit is None or limit <= 0 or len(dataset) <= limit:
        return dataset
    return dataset.select(range(limit))


def tokenize_splits_with_boundary(train, eval_dataset, tokenizer, args):
    """Emit `input_ids` (variable length, no padding) plus `prompt_len` (the
    number of leading tokens to mask in `labels`). Prompt is tokenized WITH
    special tokens (adds BOS), response WITHOUT. Truncation is applied to the
    response side; if the prompt alone exceeds `max_seq_length` the doc has no
    supervised tokens and is dropped."""

    def tok(batch):
        keys = list(batch.keys())
        rows = [
            {key: batch[key][index] for key in keys}
            for index in range(len(batch[keys[0]]))
        ]
        out_ids: list[list[int]] = []
        out_pl: list[int] = []
        for row in rows:
            prompt, response = format_example_with_boundary(row)
            prompt_ids = tokenizer(
                prompt, add_special_tokens=True
            )["input_ids"] if prompt else []
            response_ids = tokenizer(
                response, add_special_tokens=False
            )["input_ids"] if response else []
            full = prompt_ids + response_ids
            if len(full) > args.max_seq_length:
                full = full[: args.max_seq_length]
            prompt_len = min(len(prompt_ids), len(full))
            if prompt_len >= len(full):
                continue
            out_ids.append(full)
            out_pl.append(prompt_len)
        return {"input_ids": out_ids, "prompt_len": out_pl}

    num_proc = args.tokenize_num_proc or None
    train_tok = train.map(
        tok, batched=True, remove_columns=train.column_names,
        desc="Tokenizing train (with boundary)", num_proc=num_proc,
    )
    eval_tok = eval_dataset.map(
        tok, batched=True, remove_columns=eval_dataset.column_names,
        desc="Tokenizing eval (with boundary)", num_proc=num_proc,
    )
    return train_tok, eval_tok


def pack_train_dataset(train_tok, seq_length: int, pad_token_id: int):
    """Converts a per-doc tokenized HF Dataset into a Dataset of packed slots
    (one `pack_documents` slot per row)."""
    docs = [
        {"input_ids": row["input_ids"], "prompt_len": int(row["prompt_len"])}
        for row in train_tok
    ]
    slots = pack_documents(docs, seq_length=seq_length, pad_token_id=pad_token_id)
    return Dataset.from_list(slots)


# ─── column maps + split loading ──────────────────────────────────────────────


def parse_column_map(spec):
    """Parse "old=new,old2=new2" into {"old": "new", ...}. Empty/None → {}."""
    if not spec:
        return {}
    out = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"--column_map entry {pair!r} missing '='")
        old, new = pair.split("=", 1)
        out[old.strip()] = new.strip()
    return out


def apply_column_map(ds, column_map):
    if not column_map:
        return ds
    present = [old for old in column_map if old in ds.column_names]
    if not present:
        return ds
    return ds.rename_columns({old: column_map[old] for old in present})


def load_splits(args):
    """Load a single-config dataset and carve train/eval splits. Mirrors the
    HF split conventions: use an explicit eval/validation/test split if present,
    else `train_test_split` off the train split at `--eval_fraction`."""
    if args.train_file:
        data_files = {"train": args.train_file}
        if args.eval_file:
            data_files[args.eval_split] = args.eval_file
        raw = load_dataset("json", data_files=data_files)
    else:
        raw = (
            load_dataset(args.dataset_name, args.dataset_config)
            if args.dataset_config
            else load_dataset(args.dataset_name)
        )
    if not isinstance(raw, DatasetDict):
        raise ValueError("Expected load_dataset without split to return a DatasetDict.")

    if args.train_split not in raw:
        raise ValueError(
            f"Train split '{args.train_split}' not found. Available splits: {list(raw)}"
        )

    train = raw[args.train_split]
    if args.eval_split in raw:
        eval_dataset = raw[args.eval_split]
    elif "validation" in raw:
        eval_dataset = raw["validation"]
    elif "test" in raw:
        eval_dataset = raw["test"]
    else:
        split = train.train_test_split(
            test_size=args.eval_fraction, seed=args.seed, shuffle=True
        )
        train = split["train"]
        eval_dataset = split["test"]

    train = select_prefix(train.shuffle(seed=args.seed), args.max_train_samples)
    eval_dataset = select_prefix(
        eval_dataset.shuffle(seed=args.seed + 1), args.max_eval_samples
    )
    return train, eval_dataset


def load_multi_config_splits(args):
    """Load multiple configs of the same dataset, concat their train splits,
    then carve an eval split via train_test_split. Used by datasets that ship
    several sub-configs with no held-out test split (e.g. opc-sft-stage2)."""
    configs = [c.strip() for c in args.dataset_configs.split(",") if c.strip()]
    print(f"  loading {len(configs)} configs of {args.dataset_name}:")
    column_map = parse_column_map(args.column_map)
    per_config = []
    for cfg in configs:
        d = load_dataset(args.dataset_name, cfg, split=args.train_split)
        d = apply_column_map(d, column_map)
        # Keep only columns the boundary formatter consumes; extra columns
        # differ across configs and would block concatenation.
        keep = {"instruction", "output", "input", "response", "prompt", "completion"}
        drop = [c for c in d.column_names if c not in keep]
        if drop:
            d = d.remove_columns(drop)
        print(f"    {cfg}: {len(d):,} rows, columns={d.column_names}")
        per_config.append(d)
    full = concatenate_datasets(per_config)
    print(f"  concatenated: {len(full):,} rows")
    split = full.train_test_split(
        test_size=args.eval_fraction, seed=args.seed, shuffle=True,
    )
    train = select_prefix(split["train"].shuffle(seed=args.seed), args.max_train_samples)
    eval_ds = select_prefix(split["test"].shuffle(seed=args.seed + 1), args.max_eval_samples)
    return train, eval_ds


def _sanitize(name: str) -> str:
    """Filesystem-safe slug: non-alphanumeric characters -> underscores."""
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def model_tag(model_name: str) -> str:
    """Short filesystem-safe tag derived from the model name, used in the
    default --out dir (e.g. meta-llama/Llama-3.2-1B → llama32)."""
    base = model_name.split("/")[-1].lower()
    known = {
        "llama-3.2-1b": "llama32",
        "llama-3.2-3b": "llama32_3b",
        "llama-3-8b": "llama3_8b",
        "meta-llama-3-8b": "llama3_8b",
        "olmo-2-0425-1b": "olmo2_1b",
        "qwen2.5-1.5b": "qwen25_1p5b",
    }
    if base in known:
        return known[base]
    return _sanitize(base)


def main():
    parser = argparse.ArgumentParser(
        description="Build a packed Arrow cache for train.py --data_dir.",
    )
    parser.add_argument(
        "--dataset", default=None, choices=sorted(DATASET_SHORTCUTS),
        help="Built-in dataset shortcut (openmath | opc). Overrides --dataset_name.",
    )
    parser.add_argument("--model_name", default="meta-llama/Llama-3.2-1B")
    parser.add_argument(
        "--dataset_name", default=None,
        help="Generic HF dataset id (ignored when --dataset is given).",
    )
    parser.add_argument("--dataset_config", default=None,
                        help="Single config name. Mutually exclusive with --dataset_configs.")
    parser.add_argument("--dataset_configs", default=None,
                        help="Comma-separated list of configs to load and concatenate "
                             "(e.g. opc-sft-stage2's 4 sub-configs). Train splits are "
                             "concatenated, then an eval split is carved via "
                             "train_test_split with --eval_fraction.")
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--eval_file", default=None)
    parser.add_argument("--train_split", default="train")
    parser.add_argument("--eval_split", default="test")
    parser.add_argument("--eval_fraction", type=float, default=0.01)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--max_train_samples", type=int, default=1000000)
    parser.add_argument("--max_eval_samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None,
                        help="Output dir. Default: "
                             "data/<name>_packed_seq<S>_<model-tag>.")
    parser.add_argument("--column_map", default=None,
                        help='Comma-separated old=new column renames applied after load. '
                             'E.g. "query=instruction" for meta-math/MetaMathQA. '
                             'Unknown columns are silently skipped.')
    parser.add_argument("--tokenize_num_proc", type=int, default=None,
                        help="num_proc forwarded to dataset.map for tokenization. "
                             "Default single-process; set to e.g. 8 for parallel "
                             "tokenization on multi-core hosts.")
    args = parser.parse_args()

    default_tag = None
    if args.dataset:
        sc = DATASET_SHORTCUTS[args.dataset]
        args.dataset_name = sc["dataset_name"]
        if args.dataset_configs is None:
            args.dataset_configs = sc["dataset_configs"]
        if args.column_map is None:
            args.column_map = sc["column_map"]
        default_tag = sc["default_tag"]

    if args.dataset_configs and args.dataset_config:
        parser.error("Pass either --dataset_config or --dataset_configs, not both.")
    if not args.dataset_name and not args.train_file:
        parser.error(
            "No data source: pass --dataset openmath|opc, --dataset_name <hf id>, "
            "or --train_file <jsonl>."
        )

    if args.out is None:
        if default_tag is None:
            src = args.dataset_name or os.path.splitext(os.path.basename(args.train_file))[0]
            default_tag = _sanitize(src.split("/")[-1].lower())
        args.out = os.path.join(
            "data",
            f"{default_tag}_packed_seq{args.max_seq_length}_{model_tag(args.model_name)}",
        )

    # Anchor a relative --out to the repo dir, matching train.py's data_dir.
    if not os.path.isabs(args.out):
        args.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print(f"Loading tokenizer from {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading dataset splits ...")
    if args.dataset_configs:
        train_raw, eval_raw = load_multi_config_splits(args)
    else:
        train_raw, eval_raw = load_splits(args)
        column_map = parse_column_map(args.column_map)
        train_raw = apply_column_map(train_raw, column_map)
        eval_raw = apply_column_map(eval_raw, column_map)
    print(f"  train: {len(train_raw)} examples, eval: {len(eval_raw)} examples")

    print("Tokenizing ...")
    train_tok, eval_tok = tokenize_splits_with_boundary(
        train_raw, eval_raw, tokenizer, args,
    )
    print(f"  train tokens columns: {train_tok.column_names}")

    # Pack the train side offline so train.py reads slots directly and slot
    # order is deterministic across seeds; eval stays per-doc.
    n_docs = len(train_tok)
    print(f"Pre-packing train side ({n_docs} docs → slots @ seq={args.max_seq_length}) ...")
    train_tok = pack_train_dataset(
        train_tok,
        seq_length=args.max_seq_length,
        pad_token_id=tokenizer.pad_token_id,
    )
    n_slots = len(train_tok)
    print(f"  packed: {n_docs} docs → {n_slots} slots "
          f"(mean {n_docs/max(n_slots,1):.2f} docs/slot)")
    print(f"  train slot columns: {train_tok.column_names}")

    train_out = os.path.join(args.out, "train")
    eval_out = os.path.join(args.out, "eval")
    print(f"Saving to {args.out} ...")
    train_tok.save_to_disk(train_out)
    eval_tok.save_to_disk(eval_out)
    print(f"  saved {len(train_tok)} train slots    → {train_out}")
    print(f"  saved {len(eval_tok)} eval examples  → {eval_out}")


if __name__ == "__main__":
    main()
