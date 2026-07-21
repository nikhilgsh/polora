"""Sequence-packed train collator and pad-to-max eval collator.

Train examples are packed offline into fixed-length slots (see
`prepare_data.py`); `PackingCollator` stacks the pre-packed rows and builds
the per-batch 4D SDPA attention mask. Eval examples stay one document per row
and are padded to `seq_length` by `PadToMaxCollator`, preserving per-doc
cross-entropy semantics. Both collators emit static shapes, so
`torch.compile` compiles once.

Each packed slot receives a block-diagonal causal additive mask and
per-document position ids that restart at 0. Without both, documents packed
into the same slot would attend across document boundaries. The mask is
additive 4D, for SDPA attention only.

Schema (per packed train row, emitted by `pack_documents`):
  - input_ids:    list[int],  length == seq_length  (pad_token on tail)
  - labels:       list[int],  length == seq_length  (-100 on prompt + pad)
  - position_ids: list[int],  length == seq_length  (resets per doc)
  - doc_lens:     list[int],  per-doc lengths within this slot
                              (sum may be < seq_length if pad-tailed)

Schema (per eval row, consumed by `PadToMaxCollator`):
  - input_ids:    list[int],  variable length  (one document, no padding)
  - prompt_len:   int,        number of leading tokens masked out of the loss
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


# ─── primitive helpers ────────────────────────────────────────────────────────


def build_block_diagonal_causal_mask(
    doc_lens: list[int],
    seq_length: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Constructs a (1, 1, seq_length, seq_length) additive SDPA mask:
    zero on positions allowed by intra-document causality, -inf elsewhere.

    Pad-tail positions (sum(doc_lens) < seq_length) stay at -inf; their
    labels are -100, so they do not contribute to the loss.
    """
    neg_inf = torch.finfo(dtype).min
    mask = torch.full(
        (seq_length, seq_length), neg_inf, dtype=dtype, device=device
    )
    start = 0
    for length in doc_lens:
        if length <= 0:
            continue
        end = min(start + length, seq_length)
        # Causal block: zero on/below diagonal, -inf above.
        intra = torch.triu(
            torch.full((end - start, end - start), neg_inf, dtype=dtype, device=device),
            diagonal=1,
        )
        mask[start:end, start:end] = intra
        start = end
        if start >= seq_length:
            break
    return mask[None, None, :, :]


def build_packed_position_ids(
    doc_lens: list[int],
    seq_length: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Position ids restart at 0 per document; the pad tail counts up from 0
    (masked out by both loss and attention)."""
    out = torch.zeros(seq_length, dtype=torch.long, device=device)
    start = 0
    for length in doc_lens:
        if length <= 0:
            continue
        end = min(start + length, seq_length)
        out[start:end] = torch.arange(end - start, dtype=torch.long, device=device)
        start = end
        if start >= seq_length:
            break
    if start < seq_length:
        out[start:seq_length] = torch.arange(
            seq_length - start, dtype=torch.long, device=device
        )
    return out


# ─── offline packing ──────────────────────────────────────────────────────────


@dataclass
class _Doc:
    input_ids: list[int]
    prompt_len: int


def pack_documents(
    docs: "list[_Doc] | list[dict]",
    seq_length: int,
    pad_token_id: int,
    drop_zero_supervision_slots: bool = True,
) -> list[dict]:
    """Packs a stream of tokenized documents into `seq_length`-wide slots.

    Packing is next-fit: one open slot, flushed when the next document does
    not fit; earlier slots are never revisited. Labels are -100 on each
    document's first `prompt_len` tokens and on pad, and the token ids on the
    response — the same label rule `PadToMaxCollator` applies on the eval
    side.

    Args:
        docs: `_Doc` instances or dicts with `input_ids` + `prompt_len`.
        seq_length: Slot width. Documents longer than this raise ValueError;
            truncate upstream.
        pad_token_id: Token id used to fill each slot's tail.
        drop_zero_supervision_slots: If True, discards any flushed slot whose
            labels are all -100 (every token is prompt or pad). Such a slot
            has no supervised positions, so the masked cross-entropy over it
            is NaN, which would flow through `backward()` into the optimizer
            state. (Default: True)

    Returns:
        One dict per slot with input_ids, labels, position_ids (each of
        length seq_length) and doc_lens (variable length).
    """
    out: list[dict] = []
    dropped = 0
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    cur_pos: list[int] = []
    cur_doc_lens: list[int] = []

    def flush():
        nonlocal cur_ids, cur_labels, cur_pos, cur_doc_lens, dropped
        if not cur_ids:
            return
        n_pad = seq_length - len(cur_ids)
        ids = cur_ids + [pad_token_id] * n_pad
        labels = cur_labels + [-100] * n_pad
        if drop_zero_supervision_slots and all(label == -100 for label in labels):
            cur_ids, cur_labels, cur_pos, cur_doc_lens = [], [], [], []
            dropped += 1
            return
        pos = cur_pos + list(range(n_pad))
        out.append({
            "input_ids": ids,
            "labels": labels,
            "position_ids": pos,
            "doc_lens": list(cur_doc_lens),
        })
        cur_ids, cur_labels, cur_pos, cur_doc_lens = [], [], [], []

    for d in docs:
        if isinstance(d, dict):
            ids = list(d["input_ids"])
            prompt_len = int(d.get("prompt_len", 0))
        else:
            ids = list(d.input_ids)
            prompt_len = int(d.prompt_len)
        L = len(ids)
        if L == 0:
            continue
        if L > seq_length:
            raise ValueError(
                f"Document of length {L} exceeds seq_length={seq_length}; "
                f"truncate upstream."
            )
        if len(cur_ids) + L > seq_length:
            flush()
        cur_ids.extend(ids)
        # labels: -100 on prompt, real ids on response — must match PadToMaxCollator
        labels = [-100] * min(prompt_len, L) + ids[prompt_len:]
        # If prompt_len > L, every position is masked.
        if len(labels) != L:
            labels = labels[:L]
        cur_labels.extend(labels)
        cur_pos.extend(range(L))
        cur_doc_lens.append(L)
    flush()
    if drop_zero_supervision_slots and dropped:
        print(f"  [pack_documents] dropped {dropped} zero-supervision slot(s) "
              f"out of {len(out) + dropped} total ({dropped/(len(out)+dropped):.2%})")
    return out


# ─── collators ────────────────────────────────────────────────────────────────


class PackingCollator:
    """Stacks pre-packed rows (emitted by `pack_documents`) into a batch and
    builds the batched (B, 1, S, S) 4D SDPA attention_mask, one
    block-diagonal pattern per row's `doc_lens`.

    Args:
        seq_length: Slot width of the pre-packed rows.
        mask_dtype: Dtype of the additive attention mask; match the model's
            compute dtype. (Default: torch.float32)
    """

    def __init__(self, seq_length: int, mask_dtype: torch.dtype = torch.float32):
        self.seq_length = seq_length
        self.mask_dtype = mask_dtype

    def __call__(self, features: list[dict]) -> dict:
        S = self.seq_length
        input_ids = torch.tensor(
            [f["input_ids"] for f in features], dtype=torch.long
        )
        labels = torch.tensor(
            [f["labels"] for f in features], dtype=torch.long
        )
        position_ids = torch.tensor(
            [f["position_ids"] for f in features], dtype=torch.long
        )
        masks = [
            build_block_diagonal_causal_mask(
                list(f["doc_lens"]), S, self.mask_dtype, "cpu"
            )
            for f in features
        ]
        attention_mask = torch.cat(masks, dim=0)  # (B, 1, S, S)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }


class PadToMaxCollator:
    """Eval collator: pads each variable-length tokenized document to
    `seq_length`, builds a standard 2D attention_mask, and applies the prompt
    mask via labels — the same label rule as `pack_documents`. One document
    per row; shapes are static.

    Args:
        seq_length: Padded length of every row.
        pad_token_id: Token id used for padding.
    """

    def __init__(self, seq_length: int, pad_token_id: int):
        self.seq_length = seq_length
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        S = self.seq_length
        B = len(features)
        input_ids = torch.full((B, S), self.pad_token_id, dtype=torch.long)
        labels = torch.full((B, S), -100, dtype=torch.long)
        attention_mask = torch.zeros((B, S), dtype=torch.long)
        for i, f in enumerate(features):
            ids = torch.tensor(f["input_ids"], dtype=torch.long)
            prompt_len = int(f.get("prompt_len", 0))
            L = min(ids.numel(), S)
            input_ids[i, :L] = ids[:L]
            attention_mask[i, :L] = 1
            # labels: -100 on prompt, real ids on response, -100 on pad — must match pack_documents
            real_start = min(prompt_len, L)
            if real_start < L:
                labels[i, real_start:L] = ids[real_start:L]
        position_ids = torch.arange(S, dtype=torch.long).unsqueeze(0).repeat(B, 1)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }
