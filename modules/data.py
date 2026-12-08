"""Read frozen research inputs and write atomic experiment records."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def load_reviewed_answers(path: str | Path, baseline_rows: list[dict]) -> list[dict]:
    """Validate complete human review against immutable baseline content.

    Return CSV rows in baseline order, with actual booleans in is_correct.
    No inferred correctness or normalized/dequoted answers are accepted.
    """
    baseline_rows = list(baseline_rows)
    expected = {row["question_id"]: row for row in baseline_rows}
    if len(expected) != len(baseline_rows):
        raise ValueError("duplicate baseline question ID")
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "question_id",
            "question",
            "gold_answer",
            "model_answer",
            "sources",
            "is_correct",
        }
        if not required <= set(reader.fieldnames or []):
            raise ValueError("review CSV missing required columns")
        reviewed = {}
        for row in reader:
            qid = row["question_id"]
            if qid not in expected or qid in reviewed:
                raise ValueError(f"unknown or duplicate reviewed question ID: {qid}")
            baseline = expected[qid]
            for field in ("question", "gold_answer", "model_answer"):
                if row[field] != baseline[field]:
                    raise ValueError(f"{qid}: reviewed {field} differs from baseline")
            try:
                sources = json.loads(row["sources"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{qid}: invalid reviewed sources") from exc
            if sources != baseline["sources"]:
                raise ValueError(f"{qid}: reviewed sources differ from baseline")
            label = row["is_correct"].strip().lower()
            if label not in ("true", "false"):
                raise ValueError(f"{qid}: correctness must be true or false")
            row.update(is_correct=label == "true", sources=sources)
            reviewed[qid] = row
    if reviewed.keys() != expected.keys():
        raise ValueError("review CSV does not cover every baseline question")
    return [reviewed[row["question_id"]] for row in baseline_rows]


def json_text(value: Any) -> str:
    """Serialize scientific records deterministically, rejecting nonfinite numbers."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write_json(path: str | Path, value: Any, jsonl: bool = False) -> None:
    """Atomically write strict JSON or JSONL in the destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(
                "".join((json_text(row) + "\n" for row in value))
                if jsonl
                else json_text(value) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_jsonl(path: str | Path) -> list[dict]:
    """Read all nonempty JSONL records in their saved order."""
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
