"""Exact document attributions for fixed baseline and gold answers."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from .cache import DiskCache
from .data import json_text, load_reviewed_answers, read_jsonl, write_json
from .metrics import exact_loo, exact_shapley
from .scoring import SCORING_VERSION, BoundaryError, ContextOverflowError

LOG = logging.getLogger(__name__)


EXPERIMENT_VERSION = 1


def _value(score: dict) -> float:
    value = score.get("sum_logprob")
    if (
        score.get("score_status", "ok") != "ok"
        or value is None
        or (not math.isfinite(value))
    ):
        raise ValueError(f"unavailable summed-logprob value: {score}")
    return value


def run_document_question(
    example: dict, baseline_row: dict, is_correct: bool, runner: Any, cache: DiskCache
) -> dict:
    """Score all 32 coalitions sequentially, reusing baseline full scoring.

    The characteristic function is answer-token summed log probability. Every
    cached score contains the original complete scoring dictionary.
    """
    if type(is_correct) is not bool:
        raise TypeError("is_correct must be a reviewed boolean")
    documents = example["documents"]
    doc_ids = [doc["doc_id"] for doc in documents]
    if len(doc_ids) != 5 or len(set(doc_ids)) != 5:
        raise ValueError("expected five unique documents")
    for key in ("question_id", "question", "gold_answer"):
        if example[key] != baseline_row[key]:
            raise ValueError(f"baseline/sample {key} mismatch")
    if (
        "identity" in baseline_row
        and baseline_row["identity"]["runner"] != runner.identity
    ):
        raise ValueError(
            "runner identity differs from baseline; cannot reuse full scoring"
        )
    answer = baseline_row["model_answer"]
    full = 31
    values = {str(full): baseline_row["scoring"]}
    _value(values[str(full)])

    def score(mask: int, fixed_answer: str) -> dict:
        subset = [doc for index, doc in enumerate(documents) if mask & 1 << index]
        payload = {
            "question": example["question"],
            "documents": subset,
            "answer": fixed_answer,
        }
        result = cache.get("score", payload)
        if result is None:
            result = runner.score_answer(example["question"], subset, fixed_answer)
            _value(result)
            cache.put("score", payload, result)
        _value(result)
        return result

    for mask in range(full):
        values[str(mask)] = score(mask, answer)
    v = {int(mask): _value(result) for mask, result in values.items()}
    loo = exact_loo(v, doc_ids)
    shapley = exact_shapley(v, doc_ids)
    result = {
        key: baseline_row[key]
        for key in ("question_id", "question", "gold_answer", "model_answer", "sources")
    }
    result.update(
        is_correct=is_correct,
        doc_ids=doc_ids,
        token_count=baseline_row["scoring"]["token_count"],
        values=values,
        loo=loo,
        shapley=shapley,
        efficiency_error=math.fsum(shapley.values()) - (v[full] - v[0]),
    )
    if not is_correct:
        gold_values = {}
        contrastive = {"status": "ok", "gold_values": gold_values, "loo": {}}
        try:
            for mask in [full] + [full ^ 1 << index for index in range(5)]:
                gold_values[str(mask)] = score(mask, example["gold_answer"])
            contrastive["loo"] = {
                doc: loo[doc]
                - (
                    _value(gold_values[str(full)])
                    - _value(gold_values[str(full ^ 1 << index)])
                )
                for index, doc in enumerate(doc_ids)
            }
        except (BoundaryError, ContextOverflowError) as exc:
            contrastive.update(status="error", error=f"{type(exc).__name__}: {exc}")
            LOG.warning(
                "Contrastive scoring unsupported for %s: %s",
                example["question_id"],
                exc,
            )
        result["contrastive"] = contrastive
    return result


def run_document_experiments(
    config_path: str | Path,
    sample_path: str | Path,
    baseline_path: str | Path,
    review_path: str | Path | None,
    output_dir: str | Path,
    runner: Any = None,
    limit: int | None = None,
) -> list[dict]:
    """Run document-only attribution with per-mask atomic resume and provenance."""
    paths = {
        "config": Path(config_path),
        "sample": Path(sample_path),
        "baseline": Path(baseline_path),
        "review": Path(review_path),
    }
    hashes = {
        name + "_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
    }
    config = json.loads(paths["config"].read_text())
    examples = read_jsonl(sample_path)
    baseline = read_jsonl(baseline_path)
    reviewed = load_reviewed_answers(review_path, baseline)
    if any(
        (
            "sample_sha256" in row and row["sample_sha256"] != hashes["sample_sha256"]
            for row in baseline
        )
    ):
        raise ValueError("baseline sample hash differs from current document sample")
    if [ex["question_id"] for ex in examples] != [
        row["question_id"] for row in baseline
    ]:
        raise ValueError("baseline/sample question IDs or order differ")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if not examples:
        raise ValueError("empty sample")
    if runner is None:
        from .model import ModelRunner

        runner = ModelRunner(config)
    identity = {
        "experiment_version": EXPERIMENT_VERSION,
        "runner": runner.identity,
        "scoring_version": SCORING_VERSION,
        "config": config,
    }
    output_dir = Path(output_dir)
    cache = DiskCache(output_dir / ".cache", runner.identity)
    manifest_path = output_dir / "manifest.json"
    manifest = {
        **hashes,
        "identity": identity,
        "paths": {
            key: os.path.relpath(path, output_dir.parent) for key, path in paths.items()
        },
        "requested_count": len(examples[:limit]),
        "sample_count": len(examples),
        "reviewed_true": sum((row["is_correct"] for row in reviewed)),
        "reviewed_false": sum((not row["is_correct"] for row in reviewed)),
        "fact_interventions_run": False,
        "characteristic_function": "sum_logprob",
        "completed_question_ids": [],
        "completed_count": 0,
        "status": "running",
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if any((previous.get(key) != manifest[key] for key in (*hashes, "identity"))):
            archive = (
                output_dir
                / "archive"
                / hashlib.sha256(json_text(previous).encode()).hexdigest()[:16]
            )
            archive.mkdir(parents=True, exist_ok=True)
            for name in ("manifest.json", "questions.jsonl"):
                source = output_dir / name
                if source.exists():
                    os.replace(source, archive / name)
    rows = []
    write_json(manifest_path, manifest)
    for example, row, review in list(zip(examples, baseline, reviewed))[:limit]:
        result = run_document_question(
            example, row, review["is_correct"], runner, cache
        )
        from .metrics import evaluate_document_question

        result["metrics"] = evaluate_document_question(
            {int(mask): _value(value) for mask, value in result["values"].items()},
            result["doc_ids"],
            result["loo"],
            result["shapley"],
            result["sources"],
            example["supporting_doc_ids"],
            result["token_count"],
        )
        rows.append(result)
        write_json(output_dir / "questions.jsonl", rows, jsonl=True)
        manifest.update(
            completed_count=len(rows),
            completed_question_ids=[r["question_id"] for r in rows],
        )
        write_json(manifest_path, manifest)
        LOG.info(
            "Documents %s/%s: %s; 32 coalitions, contrastive=%s",
            len(rows),
            manifest["requested_count"],
            result["question_id"],
            result.get("contrastive", {}).get("status", "not_requested"),
        )
    errors = [
        row["question_id"]
        for row in rows
        if row.get("contrastive", {}).get("status") == "error"
    ]
    manifest.update(
        status="partial_contrastive" if errors else "complete",
        contrastive_error_question_ids=errors,
        all_requested_questions_complete=True,
        all_sample_questions_complete=len(rows) == len(examples),
        contrastive_requested_count=sum((not r["is_correct"] for r in rows)),
        contrastive_completed_count=sum(
            (r.get("contrastive", {}).get("status") == "ok" for r in rows)
        ),
    )
    write_json(manifest_path, manifest)
    return rows
