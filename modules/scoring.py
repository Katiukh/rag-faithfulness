"""Answer-only log likelihood with explicit token/JSON boundary diagnostics."""

from __future__ import annotations

import json
import math
from typing import Any

from .prompts import render_prompt

JSON_PREFIX = '{"answer": "'


SCORING_VERSION = "fixed-prefix-token-continuation-v3"


class BoundaryError(ValueError):
    """A tokenizer token straddles the answer and surrounding JSON."""


class ContextOverflowError(ValueError):
    """The complete untruncated sequence exceeds the context window."""


def prepare_answer(
    tokenizer: Any, question: str, documents: list[dict], answer: str
) -> dict:
    """Tokenize the fixed JSON prefix and escaped answer separately, retaining every answer token."""
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    prefix = render_prompt(tokenizer, question, documents) + JSON_PREFIX
    escaped = json.dumps(answer, ensure_ascii=False)[1:-1]
    # Define a token-continuation probability conditional on the complete fixed
    # prefix. Encoding the two sequences independently prevents BPE from merging
    # JSON syntax with answer content. No answer character/token is discarded.
    text = prefix + escaped
    start, end = len(prefix), len(prefix) + len(escaped)
    prefix_ids = list(
        tokenizer(prefix, add_special_tokens=False, truncation=False)["input_ids"]
    )
    encoded = tokenizer(
        escaped, add_special_tokens=False, return_offsets_mapping=True, truncation=False
    )
    answer_ids = list(encoded["input_ids"])
    offsets = []
    for left, right in encoded["offset_mapping"]:
        if not 0 <= left < right <= len(escaped):
            raise BoundaryError(f"invalid answer boundary offsets: {(left, right)}")
        offsets.append([start + left, start + right])
    if len(offsets) != len(answer_ids) or (escaped and not answer_ids):
        raise BoundaryError("answer content has incomplete token coverage")
    if not prefix_ids:
        raise BoundaryError("answer token has no causal predecessor")
    positions = list(range(len(prefix_ids), len(prefix_ids) + len(answer_ids)))
    return {
        "text": text,
        "input_ids": prefix_ids + answer_ids,
        "positions": positions,
        "offsets": offsets,
        "answer_span": [start, end],
    }


def context_limit(model: Any, tokenizer: Any) -> int:
    limits = [
        getattr(model.config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ]
    return min(
        (int(value) for value in limits if value and value < 10**12), default=2**31
    )


def score_batch(
    model: Any,
    tokenizer: Any,
    triples: list[tuple[str, list[dict], str]],
    device: Any = None,
) -> list[dict]:
    """Score triples in one padded forward, without generation or truncation."""
    import torch

    if not triples:
        return []
    items = [prepare_answer(tokenizer, *triple) for triple in triples]
    width = max(len(item["input_ids"]) for item in items)
    limit = context_limit(model, tokenizer)
    if width > limit:
        raise ContextOverflowError(
            f"scoring requires {width} tokens; context limit is {limit}"
        )
    device = device if device is not None else next(model.parameters()).device
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    ids = torch.full((len(items), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for index, item in enumerate(items):
        length = len(item["input_ids"])
        ids[index, :length] = torch.tensor(item["input_ids"], device=device)
        mask[index, :length] = 1
    model.eval()
    results = []
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        for index, item in enumerate(items):
            positions = item["positions"]
            if positions:
                targets = ids[index, positions]
                selected = logits[index, [p - 1 for p in positions], :].float()
                values = (
                    torch.log_softmax(selected, dim=-1)
                    .gather(1, targets[:, None])
                    .squeeze(1)
                    .cpu()
                    .tolist()
                )
            else:
                values = []
            if not all(math.isfinite(value) for value in values):
                raise FloatingPointError("non-finite answer log probabilities")
            total = math.fsum(values)
            results.append(
                {
                    "sum_logprob": total,
                    "mean_logprob": total / len(values) if values else None,
                    "token_count": len(values),
                    "token_logprobs": values,
                    "token_ids": [item["input_ids"][p] for p in positions],
                    "offsets": item["offsets"],
                    "answer_span": item["answer_span"],
                    "score_status": "ok" if values else "empty_answer",
                }
            )
    return results
