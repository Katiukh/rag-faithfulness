"""Strict model-response parsing and HotpotQA answer evaluation."""

from __future__ import annotations

import csv
import json
import os
import re
import string
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def _unique_object(pairs: Any) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: Any) -> None:
    raise ValueError(f"Non-JSON constant: {value}")


def parse_response(raw: str, valid_source_ids: Iterable[str]) -> dict:
    """Parse the whole JSON response, preserving citations even when invalid.

    Citation membership and duplication are diagnostics independent of schema
    validity. Available answer/list fields survive schema errors without repairs.
    """
    result = {
        "model_answer": None,
        "sources": [],
        "json_status": "ok",
        "invalid_source_ids": [],
        "parse_error": None,
        "duplicate_source_ids": [],
    }
    try:
        value = json.loads(
            raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (ValueError, TypeError) as exc:
        result.update(json_status="syntax_error", parse_error=str(exc))
        return result
    errors = []
    if not isinstance(value, dict):
        errors.append("Response must be a JSON object")
    else:
        answer = value.get("answer")
        sources = value.get("sources")
        if isinstance(answer, str):
            result["model_answer"] = answer
        else:
            errors.append("answer must be a string")
        if isinstance(sources, list):
            result["sources"] = sources
            if not all(isinstance(item, str) for item in sources):
                errors.append("sources must contain only strings")
        else:
            errors.append("sources must be a list of strings")
    valid = set(valid_source_ids)
    seen = set()
    for source in result["sources"]:
        if not isinstance(source, str):
            continue
        if source not in valid:
            result["invalid_source_ids"].append(source)
        if source in seen and source not in result["duplicate_source_ids"]:
            result["duplicate_source_ids"].append(source)
        seen.add(source)
    if errors:
        result.update(json_status="schema_error", parse_error="; ".join(errors))
    return result


def _normalize_answer(text: str) -> str:
    text = "".join(char for char in text.lower() if char not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_metrics(prediction: str | None, gold: str) -> dict:
    """Official HotpotQA normalization, exact match and bag-of-token F1.

    As in the official evaluator, yes/no/noanswer mismatches and token pairs
    with zero overlap (including two empty strings) have zero F1.
    """
    prediction = _normalize_answer(prediction if prediction is not None else "")
    gold = _normalize_answer(gold)
    exact_match = float(prediction == gold)
    special = {"yes", "no", "noanswer"}
    if prediction != gold and (prediction in special or gold in special):
        return {"exact_match": exact_match, "f1": 0.0}
    predicted_tokens, gold_tokens = prediction.split(), gold.split()
    common = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
    f1 = 2.0 * common / (len(predicted_tokens) + len(gold_tokens)) if common else 0.0
    return {"exact_match": exact_match, "f1": f1}


ANSWER_COLUMNS = [
    "question_id",
    "question",
    "gold_answer",
    "model_answer",
    "sources",
    "exact_match",
    "f1",
    "is_correct",
    "comment",
    "raw_response",
    "json_status",
    "invalid_source_ids",
    "parse_error",
    "duplicate_source_ids",
]


def write_answers_csv(path: str | Path, rows: Iterable[dict]) -> None:
    """Create a review CSV exclusively; existing human annotations are protected."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(
                handle, fieldnames=ANSWER_COLUMNS, quoting=csv.QUOTE_ALL
            )
            writer.writeheader()
            for row in rows:
                output = {column: row.get(column, "") for column in ANSWER_COLUMNS}
                for column in ("sources", "invalid_source_ids", "duplicate_source_ids"):
                    output[column] = json.dumps(
                        row.get(column, []), ensure_ascii=False, allow_nan=False
                    )
                writer.writerow(output)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
