"""Independent numerical checks of answer-only causal teacher forcing."""

import json
from types import SimpleNamespace

import pytest

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from modules.prompts import build_messages, render_prompt
from modules.scoring import (
    BoundaryError,
    ContextOverflowError,
    prepare_answer,
    score_batch,
)


class CharacterTokenizer:
    pad_token_id = 0
    model_max_length = 10000
    is_fast = True

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return (
            "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + "<assistant>"
        )

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [ord(c) % 255 + 1 for c in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


class TinyCausal(torch.nn.Module if torch is not None else object):
    """Deterministic causal logits using the entire preceding context."""

    def __init__(self):
        super().__init__()
        self.register_buffer("vocab", torch.arange(256).float())
        self.config = SimpleNamespace(max_position_embeddings=10000)
        self.calls = 0

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        self.calls += 1
        assert not torch.is_grad_enabled()
        context = (input_ids * attention_mask).cumsum(-1) % 256
        logits = -(self.vocab[None, None, :] - context[:, :, None]).abs() / 64
        return SimpleNamespace(logits=logits)


def test_prompt_preserves_ids_text_and_omits_labels():
    docs = [
        {
            "doc_id": "D4",
            "title": "Original",
            "sentences": [{"text": " A. "}, {"text": "B."}],
            "gold_answer": "SECRET",
            "supporting": True,
        }
    ]
    messages = build_messages("Question?", docs)
    text = json.dumps(messages)
    assert "SECRET" not in text and "supporting" not in text
    assert "D4" in text and "Original" in text and " A. B." in text
    assert render_prompt(CharacterTokenizer(), "Question?", docs).endswith(
        "<assistant>"
    )


@pytest.mark.parametrize("answer", ["ABC", "é中", 'a"b\\c\n', ""])
def test_continuation_offsets_include_only_escaped_answer(answer):
    tok = CharacterTokenizer()
    item = prepare_answer(tok, "Q", [], answer)
    escaped = json.dumps(answer, ensure_ascii=False)[1:-1]
    assert "".join(item["text"][a:b] for a, b in item["offsets"]) == escaped
    assert len(item["positions"]) == len(escaped)
    assert item["text"].endswith('{"answer": "' + escaped)


def test_invalid_answer_offsets_are_explicit_errors():
    class Merged(CharacterTokenizer):
        def __call__(self, text, **kwargs):
            encoded = super().__call__(text, **kwargs)
            if text == "XYZ":
                encoded["offset_mapping"][0] = (-1, 1)
            return encoded

    with pytest.raises(BoundaryError, match="boundary"):
        prepare_answer(Merged(), "Q", [], "XYZ")


@pytest.mark.skipif(torch is None, reason="torch installation pending")
def test_causal_sum_matches_masked_loss_and_independent_prefix_forwards():
    tok, model = CharacterTokenizer(), TinyCausal()
    triples = [("Q", [], "abc"), ("Longer question", [], "Z"), ("Q", [], "")]
    actual = score_batch(model, tok, triples, device="cpu")
    assert model.calls == 1
    for triple, result in zip(triples, actual):
        item = prepare_answer(tok, *triple)
        ids = torch.tensor([item["input_ids"]])
        with torch.inference_mode():
            logits = model(ids, attention_mask=torch.ones_like(ids)).logits
            labels = ids.clone()
            mask = torch.zeros_like(ids, dtype=torch.bool)
            mask[:, item["positions"]] = True
            labels[~mask] = -100
            if item["positions"]:
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, 256),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                assert result["sum_logprob"] == pytest.approx(
                    -loss.item() * len(item["positions"]), abs=2e-5
                )
            independent = []
            for position in item["positions"]:
                prefix = ids[:, :position]
                one = model(prefix, attention_mask=torch.ones_like(prefix)).logits[
                    0, -1
                ]
                independent.append(F.log_softmax(one, dim=-1)[ids[0, position]].item())
        assert result["token_logprobs"] == pytest.approx(independent)
        assert result["sum_logprob"] == pytest.approx(sum(independent))
        assert result["mean_logprob"] == (
            pytest.approx(sum(independent) / len(independent)) if independent else None
        )
        single = score_batch(model, tok, [triple], device="cpu")[0]
        assert single == result


@pytest.mark.skipif(torch is None, reason="torch installation pending")
def test_context_overflow_rejected_without_forward():
    model = TinyCausal()
    model.config.max_position_embeddings = 10
    with pytest.raises(ContextOverflowError):
        score_batch(model, CharacterTokenizer(), [("Q", [], "A")], device="cpu")
    assert model.calls == 0


def test_model_runner_rejects_mutable_revision_before_loading():
    from modules.model import ModelRunner

    with pytest.raises(ValueError, match="revision"):
        ModelRunner({"model": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "main"})


def test_generation_decode_preserves_internal_special_tokens_and_only_strips_stop():
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    from modules.model import decode_generated

    backend = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "Lon": 1, "<|vision_start|>": 2, "don": 3, "<|im_end|>": 4},
            unk_token="[UNK]",
        )
    )
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        additional_special_tokens=["<|vision_start|>"],
    )
    raw, complete = decode_generated(tokenizer, [1, 2, 3, 4], {4})
    assert raw == "Lon<|vision_start|>don"
    assert complete == "Lon<|vision_start|>don<|im_end|>"


@pytest.mark.parametrize(
    "answer",
    [
        '"Brotherly Leader" of the Great Socialist People\'s Libyan Arab Jamahiriya',
        '"President" of the Great Socialist People\'s Libyan Arab Jamahiriya',
        'é中 🙂 \\ "quoted"\n',
        "e\u0301 and \\u1234",
        "",
    ],
)
def test_pinned_tokenizer_answer_is_complete_continuation_of_fixed_prefix(answer):
    from pathlib import Path

    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    cfg = json.loads(Path("data/model_config.json").read_text())
    try:
        tok = AutoTokenizer.from_pretrained(
            cfg["model"],
            revision=cfg["revision"],
            cache_dir=cfg["cache_dir"],
            local_files_only=True,
        )
    except OSError:
        pytest.skip("Pinned tokenizer is not cached; model dependencies are optional")
    item = prepare_answer(tok, "Quoted answer?", [], answer)
    prefix = render_prompt(tok, "Quoted answer?", []) + '{"answer": "'
    escaped = json.dumps(answer, ensure_ascii=False)[1:-1]
    prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    answer_ids = tok(escaped, add_special_tokens=False)["input_ids"]
    assert item["input_ids"] == prefix_ids + answer_ids
    assert item["positions"] == list(
        range(len(prefix_ids), len(prefix_ids) + len(answer_ids))
    )
    assert item["answer_span"] == [len(prefix), len(prefix) + len(escaped)]
    assert all(
        len(prefix) <= a < b <= len(prefix) + len(escaped) for a, b in item["offsets"]
    )
    # NFC normalization belongs to the pinned tokenizer, not an edit of the answer.
    normalized = tok.backend_tokenizer.normalizer.normalize_str(escaped)
    assert tok.decode(answer_ids, clean_up_tokenization_spaces=False) == normalized
