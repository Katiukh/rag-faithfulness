"""Research helpers for baseline."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from modules.answers import answer_metrics, parse_response, write_answers_csv
from modules.cache import DiskCache

from .data import write_json

LOG = logging.getLogger(__name__)


def _versions() -> dict:
    result = {"python": platform.python_version()}
    for name in ("torch", "transformers", "tokenizers", "numpy"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def run_baseline(
    config_path: str | Path,
    sample_path: str | Path,
    output_dir: str | Path,
    answers_path: str | Path,
    limit: int | None = None,
    runner: Any = None,
) -> list[dict]:
    """Resume per-question work and publish CSV only after full requested coverage.

    ``runner`` is an injectable model boundary; production calls construct the
    pinned ModelRunner. Existing review CSVs always require a new destination.
    """
    config_path, sample_path = (Path(config_path), Path(sample_path))
    output_dir, answers_path = (Path(output_dir), Path(answers_path))
    if answers_path.exists():
        raise FileExistsError(f"Refusing to overwrite review CSV: {answers_path}")
    config_bytes, sample_bytes = (config_path.read_bytes(), sample_path.read_bytes())
    config = json.loads(config_bytes)
    if config.get("do_sample", False) is not False:
        raise ValueError("Baseline requires greedy decoding (do_sample=False)")
    examples = [
        json.loads(line)
        for line in sample_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    all_ids = [example["question_id"] for example in examples]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate question IDs in sample")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        examples = examples[:limit]
    if not examples:
        raise ValueError("Sample is empty")
    sample_hash = hashlib.sha256(sample_bytes).hexdigest()
    if runner is None:
        from modules.model import ModelRunner

        runner = ModelRunner(config)
    identity = {
        "pipeline_version": 1,
        "runner": runner.identity,
        "config": config,
        "versions": _versions(),
        "do_sample": False,
    }
    cache = DiskCache(output_dir / ".cache", identity)
    records = DiskCache(output_dir / "records", identity)
    rows = []
    for index, example in enumerate(examples):
        record_payload = {"sample_sha256": sample_hash, "example": example}
        row = records.get("baseline_record", record_payload)
        if row is None:
            question, documents = (example["question"], example["documents"])
            payload = {
                "sample_sha256": sample_hash,
                "question": question,
                "documents": documents,
            }
            generated = cache.get("generation", payload)
            if generated is None:
                generated = runner.generate(question, documents)
                cache.put("generation", payload, generated)
            parsed = parse_response(
                generated["raw_response"], [doc["doc_id"] for doc in documents]
            )
            answer = parsed["model_answer"]
            if answer is None:
                scoring = {
                    "score_status": "unavailable_answer",
                    "sum_logprob": None,
                    "mean_logprob": None,
                    "token_count": 0,
                }
            else:
                score_payload = {**payload, "answer": answer}
                scoring = cache.get("score", score_payload)
                if scoring is None:
                    try:
                        scoring = runner.score_answer(question, documents, answer)
                    except ValueError as exc:
                        scoring = {
                            "score_status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "sum_logprob": None,
                            "mean_logprob": None,
                            "token_count": 0,
                        }
                        LOG.warning(
                            "Scoring failed for %s: %s", example["question_id"], exc
                        )
                    cache.put("score", score_payload, scoring)
            row = {
                "question_id": example["question_id"],
                "question": question,
                "gold_answer": example["gold_answer"],
                **generated,
                **parsed,
                **answer_metrics(answer, example["gold_answer"]),
                "scoring": scoring,
                "score_status": scoring.get(
                    "score_status", scoring.get("status", "ok")
                ),
                "score_error": scoring.get("error"),
                "is_correct": "",
                "comment": "",
                "sample_sha256": sample_hash,
                "identity": identity,
            }
            records.put("baseline_record", record_payload, row)
        rows.append(row)
        LOG.info(
            "Baseline %s/%s: %s (%s)",
            index + 1,
            len(examples),
            example["question_id"],
            row["json_status"],
        )
    requested_ids = [example["question_id"] for example in examples]
    completed_ids = [row["question_id"] for row in rows]
    if completed_ids != requested_ids:
        raise ValueError("Baseline coverage mismatch; CSV not published")
    write_json(output_dir / "answers.jsonl", rows, jsonl=True)
    manifest = {
        "identity": identity,
        "sample_sha256": sample_hash,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "sample_path": os.path.relpath(sample_path, output_dir.parent),
        "config_path": os.path.relpath(config_path, output_dir.parent),
        "versions": identity["versions"],
        "sample_question_count": len(all_ids),
        "requested_count": len(requested_ids),
        "completed_count": len(rows),
        "requested_question_ids": requested_ids,
        "completed_question_ids": completed_ids,
        "all_requested_questions_complete": True,
        "all_sample_questions_complete": completed_ids == all_ids,
        "annotation_experiments_run": False,
        "json_status_counts": {
            status: sum((row["json_status"] == status for row in rows))
            for status in ("ok", "syntax_error", "schema_error")
        },
        "mean_exact_match": sum((row["exact_match"] for row in rows)) / len(rows),
        "mean_f1": sum((row["f1"] for row in rows)) / len(rows),
    }
    write_json(output_dir / "manifest.json", manifest)
    write_answers_csv(answers_path, rows)
    return rows
