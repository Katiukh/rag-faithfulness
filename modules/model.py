"""Pinned local Hugging Face model, greedy generation and fixed-answer scoring."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
from typing import Any

from .prompts import PROMPT_VERSION, SYSTEM_INSTRUCTION, render_prompt
from .scoring import (
    JSON_PREFIX,
    SCORING_VERSION,
    ContextOverflowError,
    context_limit,
    score_batch,
)


def decode_generated(
    tokenizer: Any, generated: list[int], eos_ids: set[int]
) -> tuple[str, str]:
    """Strip only the terminal EOS while keeping the complete decoded response."""
    complete = tokenizer.decode(
        generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    content = generated[:-1] if generated and generated[-1] in eos_ids else generated
    return tokenizer.decode(
        content, skip_special_tokens=False, clean_up_tokenization_spaces=False
    ), complete


class ModelRunner:
    def __init__(self, config: dict) -> None:
        revision = config.get("revision", "")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(
                "model revision must be an immutable 40-character commit SHA"
            )
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = dict(config)
        self.device = torch.device(config.get("device", "cuda"))
        dtype_name = config.get("dtype", "bfloat16")
        if dtype_name not in ("float32", "float16", "bfloat16"):
            raise ValueError(f"unsupported dtype: {dtype_name}")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.manual_seed(config.get("seed", 42))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(config.get("seed", 42))
        common = dict(
            revision=revision,
            cache_dir=config.get("cache_dir"),
            trust_remote_code=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model"], use_fast=True, **common
        )
        if not self.tokenizer.is_fast:
            raise ValueError("fast tokenizer required for answer offsets")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                config["model"],
                torch_dtype=getattr(torch, dtype_name),
                use_safetensors=True,
                attn_implementation="sdpa",
                **common,
            )
            .to(self.device)
            .eval()
        )
        template = self.tokenizer.chat_template
        self.identity = {
            "model": config["model"],
            "revision": revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "tokenizer_revision": self.tokenizer.init_kwargs.get(
                "_commit_hash", revision
            ),
            "tokenizer_class": type(self.tokenizer).__name__,
            "tokenizer_vocab_size": len(self.tokenizer),
            "chat_template": template,
            "chat_template_sha256": hashlib.sha256(str(template).encode()).hexdigest(),
            "prompt_version": PROMPT_VERSION,
            "system_instruction": SYSTEM_INSTRUCTION,
            "scoring_version": SCORING_VERSION,
            "scoring_json_prefix": JSON_PREFIX,
            "device": str(self.device),
            "dtype": str(self.model.dtype),
            "device_name": torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda"
            else "cpu",
            "context_limit": context_limit(self.model, self.tokenizer),
            "seed": config.get("seed", 42),
            "attention_implementation": "sdpa",
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "tokenizers", "safetensors")
            },
        }

    def generate(self, question: str, documents: list[dict]) -> dict:
        import torch

        prompt = render_prompt(self.tokenizer, question, documents)
        encoded = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt", truncation=False
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        length = encoded["input_ids"].shape[1]
        maximum = self.config.get("max_new_tokens", 256)
        if maximum < 1:
            raise ValueError("max_new_tokens must be positive")
        limit = context_limit(self.model, self.tokenizer)
        if length + maximum > limit:
            raise ContextOverflowError(
                f"prompt ({length}) + max_new_tokens ({maximum}) exceeds {limit}"
            )
        self.model.eval()
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=maximum,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = output[0, length:].cpu().tolist()
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        raw, complete = decode_generated(self.tokenizer, generated, eos_ids)
        return {
            "raw_response": raw,
            "raw_decoded_response": complete,
            "generated_token_ids": generated,
            "prompt_token_count": length,
            "generated_token_count": len(generated),
            "truncated": len(generated) >= maximum
            and (not generated or generated[-1] not in eos_ids),
        }

    def score_answer(self, question: str, documents: list[dict], answer: str) -> dict:
        return self.score_batch([(question, documents, answer)])[0]

    def score_batch(self, triples: list[tuple[str, list[dict], str]]) -> list[dict]:
        return score_batch(self.model, self.tokenizer, triples, device=self.device)
