"""Research helpers for robustness."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

from .cache import DiskCache
from .data import load_reviewed_answers, read_jsonl, write_json
from .interventions import apply_intervention, read_annotations
from .metrics import exact_loo, exact_shapley


def coalition_attributions(values: dict[int, float], doc_ids: list[str]) -> dict:
    n = len(doc_ids)
    full = (1 << n) - 1
    if n < 1 or len(set(doc_ids)) != n or set(values) != set(range(1 << n)):
        raise ValueError("Invalid coalition game")
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite coalition value")
    loo = exact_loo(values, doc_ids)
    shapley = exact_shapley(values, doc_ids)
    error = math.fsum(shapley.values()) - (values[full] - values[0])
    if abs(error) > 1e-8:
        raise ArithmeticError("Shapley completeness failed")
    return {
        "doc_ids": doc_ids,
        "loo": loo,
        "shapley": shapley,
        "efficiency_error": error,
    }


def aligned_distance(original: dict[str, float], modified: dict[str, float]) -> float:
    """Return L2 after matching document IDs; reject differing feature sets."""
    if set(original) != set(modified):
        raise ValueError("L2 requires the same document identities")
    return math.sqrt(math.fsum((modified[d] - original[d]) ** 2 for d in original))


def position_variants(example: dict) -> list[dict]:
    """Return four cyclic shifts and one reverse, preserving document identities."""
    docs = example["documents"]
    n = len(docs)
    orders = [(f"rotate_{i}", docs[i:] + docs[:i]) for i in range(1, n)] + [
        ("reverse", list(reversed(docs)))
    ]
    return [
        {
            "variant_id": name,
            "variant_type": "permutation",
            "documents": copy.deepcopy(ds),
        }
        for name, ds in orders
    ]


def duplicate_variant(example: dict) -> dict:
    # First supporting document in original context order; independent of outcomes.
    """Append an exact copy of the first supporting document with a new ID."""
    source = next(
        d for d in example["documents"] if d["doc_id"] in example["supporting_doc_ids"]
    )
    docs = copy.deepcopy(example["documents"])
    used = {d["doc_id"] for d in docs}
    i = 1
    while f"D{i}" in used:
        i += 1
    duplicate = copy.deepcopy(source)
    duplicate["doc_id"] = f"D{i}"
    docs.append(duplicate)
    return {
        "variant_id": "duplicate_first_supporting",
        "variant_type": "duplication",
        "documents": docs,
        "source_doc_id": source["doc_id"],
        "copy_doc_id": duplicate["doc_id"],
    }


def paraphrase_variant(example: dict, change: dict) -> dict:
    """Replace one checked sentence in a fresh copy of the original context."""
    docs = copy.deepcopy(example["documents"])
    doc = next(d for d in docs if d["doc_id"] == change["doc_id"])
    sentence = next(
        s for s in doc["sentences"] if s["sentence_id"] == change["sentence_id"]
    )
    if (
        sentence["text"] != change["original_sentence"]
        or not change["modified_sentence"].strip()
        or sentence["text"] == change["modified_sentence"]
    ):
        raise ValueError("Paraphrase source/target mismatch")
    sentence["text"] = change["modified_sentence"]
    return {
        "variant_id": "local_paraphrase",
        "variant_type": "paraphrase",
        "documents": docs,
        "change": change,
    }


def evaluate_context(
    question: str, documents: list[dict], answer: str, runner: Any, cache: DiskCache
) -> dict:
    """Evaluate every ordered-context coalition for an unchanged answer."""
    values = {}
    for mask in range(1 << len(documents)):
        subset = [d for i, d in enumerate(documents) if mask & (1 << i)]
        payload = {"question": question, "documents": subset, "answer": answer}
        score = cache.get("score", payload)
        if score is None:
            score = runner.score_answer(question, subset, answer)
            if score.get("sum_logprob") is None or not math.isfinite(
                score["sum_logprob"]
            ):
                raise ValueError("Unavailable score")
            cache.put("score", payload, score)
        values[mask] = score["sum_logprob"]
    result = coalition_attributions(values, [d["doc_id"] for d in documents])
    result["values"] = {str(m): v for m, v in values.items()}
    return result


LOG = logging.getLogger(__name__)


def run_robustness(
    root: str | Path = ".",
    runner: Any = None,
    limit: int | None = None,
    results_dir: str | Path | None = None,
    review_path: str | Path | None = None,
) -> list[dict]:
    """Score all frozen context variants; preserve answers and resume cached coalitions."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    root = Path(root).resolve()
    results = root / (results_dir or "results")
    review_path = root / (review_path or "data/answers_reviewed.csv")
    out = results / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "sample": "data/sample.jsonl",
        "baseline": str(results / "baseline/answers.jsonl"),
        "review": str(review_path or root / "data/answers_reviewed.csv"),
        "annotations": "data/annotations/interventions.csv",
        "changes": "data/annotations/changes.csv",
        "paraphrases": "data/robustness/paraphrases.jsonl",
        "config": "data/model_config.json",
    }
    hashes = {
        k: hashlib.sha256((root / v).read_bytes()).hexdigest() for k, v in files.items()
    }
    sample = read_jsonl(root / files["sample"])
    baseline = read_jsonl(root / files["baseline"])
    review = load_reviewed_answers(root / files["review"], baseline)
    paraphrases = read_jsonl(root / files["paraphrases"])
    bypar = {r["question_id"]: r for r in paraphrases}
    if len(paraphrases) != len(sample) or len(bypar) != len(sample):
        raise ValueError("Need one independent paraphrase per question")
    if [q["question_id"] for q in sample] != [r["question_id"] for r in baseline]:
        raise ValueError("Baseline/sample ordering mismatch")
    for q, b in zip(sample, baseline):
        if b.get("sample_sha256") != hashes["sample"] or any(
            q[k] != b[k] for k in ("question", "gold_answer")
        ):
            raise ValueError("Baseline source context mismatch")
    annotations = read_annotations(root / files["annotations"])
    cfns = {
        (a["question_id"], a["intervention_type"]): a
        for a in annotations
        if a["intervention_type"] in ("Counterfactual", "Nonsensical")
    }
    # Preflight all variants before loading the model.
    plans = []
    for q, b, label in zip(sample, baseline, review):
        variants = position_variants(q) + [
            paraphrase_variant(q, bypar[q["question_id"]]),
            duplicate_variant(q),
        ]
        for kind in ("Counterfactual", "Nonsensical"):
            a = copy.deepcopy(cfns[(q["question_id"], kind)])
            a["approved"] = "true"
            variants.append(
                {
                    "variant_id": kind.lower(),
                    "variant_type": kind,
                    "documents": apply_intervention(q, a)["documents"],
                }
            )
        plans.append((q, b, label["is_correct"], variants))
    if runner is None:
        from .model import ModelRunner

        runner = ModelRunner(json.loads((root / files["config"]).read_text()))
    if any(b["identity"]["runner"] != runner.identity for b in baseline):
        raise ValueError("Model/scoring identity mismatch")
    identity = {
        "version": 1,
        "runner": runner.identity,
        "inputs": hashes,
        "fixed_answer": "original_model_answer",
        "permutation_orders": "four_cyclic_shifts_and_reverse",
        "paraphrase_scope": "one_supporting_sentence",
        "duplication": "first_supporting_doc_appended_new_id",
        "cf_ns": "existing_contexts_no_regeneration",
    }
    mp = out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text())["identity"] != identity:
        raise ValueError("Robustness provenance changed; use a new output directory")
    cache = DiskCache(results / "documents/.cache", runner.identity)
    records = DiskCache(out / "records", identity)
    primary = {
        r["question_id"]: r for r in read_jsonl(results / "documents/questions.jsonl")
    }
    # Baseline games seed all already-computed scores, without reevaluation.
    for q, b, _, _ in plans:
        r = primary[q["question_id"]]
        for mask, score in r["values"].items():
            ds = [d for i, d in enumerate(q["documents"]) if int(mask) & (1 << i)]
            cache.put(
                "score",
                {
                    "question": q["question"],
                    "documents": ds,
                    "answer": b["model_answer"],
                },
                score,
            )
    rows = []
    requested = sum(len(p[3]) for p in plans[:limit])
    manifest = {
        "identity": identity,
        "status": "running",
        "requested_contexts": requested,
        "completed_contexts": 0,
        "question_count": len(plans[:limit]),
        "generation_calls": 0,
    }
    write_json(mp, manifest)
    for q, b, correct, variants in plans[:limit]:
        for variant in variants:
            payload = {
                "question_id": q["question_id"],
                "variant_id": variant["variant_id"],
            }
            result = records.get("robustness_context", payload)
            if result is None:
                attrs = evaluate_context(
                    q["question"],
                    variant["documents"],
                    b["model_answer"],
                    runner,
                    cache,
                )
                result = {
                    **payload,
                    "variant_type": variant["variant_type"],
                    "is_correct": correct,
                    "fixed_answer": b["model_answer"],
                    "answer_token_count": b["scoring"]["token_count"],
                    "original_doc_ids": [d["doc_id"] for d in q["documents"]],
                    **{
                        k: v
                        for k, v in variant.items()
                        if k not in ("documents", "variant_id", "variant_type")
                    },
                    **attrs,
                }
                records.put("robustness_context", payload, result)
            rows.append(result)
            manifest["completed_contexts"] = len(rows)
            write_json(out / "contexts.jsonl", rows, jsonl=True)
            write_json(mp, manifest)
            LOG.info(
                "Robustness %s/%s %s %s",
                len(rows),
                requested,
                q["question_id"],
                variant["variant_id"],
            )
    for k, v in files.items():
        if hashlib.sha256((root / v).read_bytes()).hexdigest() != hashes[k]:
            raise RuntimeError("Source file changed during execution: " + v)
    manifest.update(status="complete", all_questions_complete=len(plans[:limit]) == 50)
    write_json(mp, manifest)
    return rows
