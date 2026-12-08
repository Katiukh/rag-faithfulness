"""Reviewable groups of independent sentence edits; no model inference."""

from __future__ import annotations

import copy
import csv
from collections import Counter
from pathlib import Path
from typing import Any

FIELDS = [
    "intervention_id",
    "question_id",
    "question",
    "gold_answer",
    "supporting_fact_id",
    "anchor_doc_id",
    "anchor_sentence_id",
    "supporting_sentence",
    "intervention_type",
    "status",
    "alternative_answer",
    "gold_supported",
    "supporting_annotation_complete",
    "fact_redundant",
    "n_changes",
    "n_documents_changed",
    "approved",
    "comment",
]


CHANGE_FIELDS = [
    "intervention_id",
    "change_index",
    "doc_id",
    "sentence_id",
    "original_sentence",
    "modified_sentence",
    "reason",
]


TYPES = ("Deletion", "Counterfactual", "Nonsensical", "Control")


QUESTION_TYPES = ("Counterfactual", "Nonsensical", "Control")


FACT_TYPES = ("Deletion",)


FLAGS = ("true", "false", "unknown")


def _integer(value: Any) -> int:
    if str(value) != str(int(value)) or int(value) < 0:
        raise ValueError("expected nonnegative integer")
    return int(value)


def _target(example: dict, doc_id: str, sentence_id: int) -> tuple[dict, dict]:
    sid = _integer(sentence_id)
    for doc in example["documents"]:
        if doc["doc_id"] == doc_id:
            for sentence in doc["sentences"]:
                if sentence["sentence_id"] == sid:
                    return (doc, sentence)
    raise ValueError("target document/sentence not found")


def _row_errors(example: dict, row: dict, require_approved: bool = False) -> list[str]:
    errors = []
    missing = (set(FIELDS) | {"changes"}) - row.keys()
    if missing:
        return [f"missing fields: {sorted(missing)}"]
    if None in row or any((row[k] is None for k in FIELDS)):
        return ["malformed row or missing cell"]
    if row["question_id"] != example["question_id"]:
        errors.append("question ID mismatch")
    if (
        row["question"] != example["question"]
        or row["gold_answer"] != example["gold_answer"]
    ):
        errors.append("question/gold text differs from sample")
    kind = row["intervention_type"]
    sf = next(
        (
            f
            for f in example["supporting_facts"]
            if f["supporting_fact_id"] == row["supporting_fact_id"]
        ),
        None,
    )
    if kind in QUESTION_TYPES:
        if any(
            (
                row[k] != ""
                for k in (
                    "supporting_fact_id",
                    "anchor_doc_id",
                    "anchor_sentence_id",
                    "supporting_sentence",
                    "fact_redundant",
                )
            )
        ):
            errors.append(
                f"{kind} must not be linked to a supporting_fact_id or anchor"
            )
    elif sf is None:
        errors.append("unknown supporting_fact_id")
    elif (
        row["anchor_doc_id"],
        str(row["anchor_sentence_id"]),
        row["supporting_sentence"],
    ) != (sf["doc_id"], str(sf["sentence_id"]), sf["text"]):
        errors.append("anchor original fields differ from sample")
    if kind not in TYPES:
        errors.append("unknown intervention_type")
    expected_id = (
        f"{row['question_id']}:{kind}"
        if kind in QUESTION_TYPES
        else f"{row['supporting_fact_id']}:{kind}"
    )
    if row["intervention_id"] != expected_id:
        errors.append("intervention_id must identify fact and type")
    approval = str(row["approved"]).strip().lower()
    if approval not in ("", "true", "false"):
        errors.append("approved must be blank, true, or false")
    if require_approved and approval != "true":
        errors.append("row is not approved")
    for field in (
        ("gold_supported", "supporting_annotation_complete")
        if kind in QUESTION_TYPES
        else ("gold_supported", "supporting_annotation_complete", "fact_redundant")
    ):
        if row[field] not in FLAGS:
            errors.append(f"{field} must be true, false, or unknown")
    if kind == "Nonsensical" and row["alternative_answer"] != "":
        errors.append("Nonsensical requires empty alternative_answer")
    status = row["status"]
    if status not in ("candidate", "unresolved"):
        errors.append("status must be candidate or unresolved")
    if status == "unresolved" and (require_approved or approval == "true"):
        errors.append("unresolved intervention cannot be approved or applied")
    changes = row["changes"]
    if not isinstance(changes, list):
        return errors + ["changes must be a list"]
    if status == "unresolved":
        if (
            kind not in ("Counterfactual", "Nonsensical")
            or changes
            or row["alternative_answer"].strip()
            or (not row["comment"].strip())
        ):
            errors.append(
                "unresolved replacement requires no changes/alternative and an explanatory comment"
            )
    elif not changes:
        errors.append("candidate requires at least one change")
    targets, docs = (set(), set())
    for index, change in enumerate(changes, 1):
        needed = set(CHANGE_FIELDS) - {"intervention_id", "change_index"}
        if not isinstance(change, dict) or set(change) != needed:
            errors.append(f"change {index}: fields must be {sorted(needed)}")
            continue
        try:
            _, target = _target(example, change["doc_id"], change["sentence_id"])
            sid = _integer(change["sentence_id"])
        except (ValueError, TypeError, OverflowError) as exc:
            errors.append(f"change {index}: {exc}")
            continue
        key = (change["doc_id"], sid)
        if key in targets:
            errors.append(f"change {index}: duplicate target")
        targets.add(key)
        docs.add(change["doc_id"])
        if change["original_sentence"] != target["text"]:
            errors.append(
                f"change {index}: original_sentence differs from immutable sample"
            )
        if not isinstance(change["reason"], str) or not change["reason"].strip():
            errors.append(f"change {index}: reason is required")
        modified = change["modified_sentence"]
        if not isinstance(modified, str):
            errors.append(f"change {index}: modified_sentence must be a string")
        elif kind in ("Deletion", "Control"):
            if modified != "":
                errors.append("deletion/Control requires empty modified_sentence")
        elif not modified.strip() or modified == target["text"]:
            errors.append(
                f"change {index}: replacement must change a nonempty sentence"
            )
    for field, expected in (
        ("n_changes", len(changes)),
        ("n_documents_changed", len(docs)),
    ):
        try:
            if _integer(row[field]) != expected:
                errors.append(f"{field} does not match changes")
        except (ValueError, TypeError, OverflowError):
            errors.append(f"{field} must be a nonnegative integer")
    if status == "candidate":
        if kind in ("Deletion", "Control"):
            if len(changes) != 1:
                errors.append("Deletion/Control must target exactly one sentence")
            if row["alternative_answer"] != "":
                errors.append("deletions require an empty alternative_answer")
        if kind == "Control":
            supporting = {
                (f["doc_id"], f["sentence_id"]) for f in example["supporting_facts"]
            }
            if targets & supporting:
                errors.append("Control targets a supporting sentence")
        elif kind in FACT_TYPES and sf:
            anchor = (sf["doc_id"], sf["sentence_id"])
            if anchor not in targets:
                errors.append("intervention must include anchor supporting sentence")
        if kind == "Counterfactual":
            alternative = str(row["alternative_answer"]).strip()
            if not alternative:
                errors.append(
                    "Counterfactual candidate requires a unique alternative_answer"
                )
            elif alternative.casefold() == example["gold_answer"].strip().casefold():
                errors.append("Counterfactual alternative must differ from gold")
    return errors


def validate_interventions(
    sample: list[dict], rows: list[dict], require_approved: bool = False
) -> list[str]:
    """Validate structure/identity; plausibility/minimality need semantic review."""
    examples = {ex["question_id"]: ex for ex in sample}
    counts, errors, gold_flags, redundancy_flags, seen = ({}, [], {}, {}, set())
    question_counts = {kind: Counter() for kind in QUESTION_TYPES}
    completeness_flags = {}
    for index, row in enumerate(rows, start=2):
        qid = row.get("question_id")
        if qid not in examples:
            errors.append(f"CSV row {index}: unknown question_id {qid}")
            continue
        errors.extend(
            (
                f"CSV row {index}: {e}"
                for e in _row_errors(examples[qid], row, require_approved)
            )
        )
        iid = row.get("intervention_id")
        if iid in seen:
            errors.append(f"CSV row {index}: duplicate intervention_id")
        seen.add(iid)
        fid = row.get("supporting_fact_id")
        gold_flags.setdefault(qid, set()).add(row.get("gold_supported"))
        completeness_flags.setdefault(qid, set()).add(
            row.get("supporting_annotation_complete")
        )
        if row.get("intervention_type") in QUESTION_TYPES:
            question_counts[row["intervention_type"]][qid] += 1
        else:
            counts.setdefault(fid, Counter())[row.get("intervention_type")] += 1
            redundancy_flags.setdefault(fid, set()).add(row.get("fact_redundant"))
    for qid, flags in gold_flags.items():
        if len(flags) != 1:
            errors.append(f"{qid}: inconsistent gold_supported across question rows")
    for fid, flags in redundancy_flags.items():
        if len(flags) != 1:
            errors.append(f"{fid}: inconsistent fact_redundant across variants")
    for qid, flags in completeness_flags.items():
        if len(flags) != 1:
            errors.append(
                f"{qid}: inconsistent supporting_annotation_complete across question rows"
            )
    for ex in sample:
        for kind in QUESTION_TYPES:
            if question_counts[kind][ex["question_id"]] != 1:
                errors.append(
                    f"{ex['question_id']}: expected exactly one {kind} per question"
                )
        for sf in ex["supporting_facts"]:
            if counts.get(sf["supporting_fact_id"], Counter()) != Counter(FACT_TYPES):
                errors.append(
                    f"{sf['supporting_fact_id']}: expected exactly one Deletion per fact"
                )
    for ex in sample:
        pair = {
            r["intervention_type"]: r
            for r in rows
            if r.get("question_id") == ex["question_id"]
            and r.get("intervention_type") in ("Counterfactual", "Nonsensical")
        }
        if len(pair) == 2:
            targets = lambda r: {
                (c["doc_id"], str(c["sentence_id"]), c["original_sentence"])
                for c in r["changes"]
            }
            if targets(pair["Counterfactual"]) != targets(pair["Nonsensical"]):
                errors.append(f"{ex['question_id']}: paired CF/NS targets must match")
    return errors


def write_annotations(path: str | Path, rows: list[dict]) -> None:
    """Write editable metadata and long-form changes, refusing either overwrite."""
    path = Path(path)
    details = path.with_name("changes.csv")
    for target in (path, details):
        if target.exists():
            raise FileExistsError(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("x", encoding="utf-8-sig", newline="") as meta,
        details.open("x", encoding="utf-8-sig", newline="") as edits,
    ):
        writer = csv.DictWriter(meta, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
        detail_writer = csv.DictWriter(
            edits, fieldnames=CHANGE_FIELDS, quoting=csv.QUOTE_ALL
        )
        writer.writeheader()
        detail_writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in FIELDS})
            for index, change in enumerate(row["changes"], 1):
                detail_writer.writerow(
                    {
                        "intervention_id": row["intervention_id"],
                        "change_index": index,
                        **change,
                    }
                )


def _read_csv(path: str | Path, fields: list[str]) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"{path}: CSV header mismatch")
        rows = list(reader)
    if any((None in r or any((v is None for v in r.values())) for r in rows)):
        raise ValueError(f"{path}: malformed CSV row")
    return rows


def read_annotations(
    path: str | Path, changes_path: str | Path | None = None
) -> list[dict]:
    """Join the two editable CSVs without dropping orphan or duplicate entries."""
    path = Path(path)
    rows = _read_csv(path, FIELDS)
    by_id = {}
    for row in rows:
        if row["intervention_id"] in by_id:
            raise ValueError("duplicate intervention_id")
        for field in ("anchor_sentence_id", "n_changes", "n_documents_changed"):
            if (
                field != "anchor_sentence_id"
                or row["intervention_type"] not in QUESTION_TYPES
            ):
                row[field] = _integer(row[field])
        row["changes"] = []
        by_id[row["intervention_id"]] = row
    grouped = {iid: {} for iid in by_id}
    for detail in _read_csv(
        changes_path or path.with_name("changes.csv"), CHANGE_FIELDS
    ):
        iid = detail["intervention_id"]
        if iid not in grouped:
            raise ValueError(f"unknown intervention in changes.csv: {iid}")
        index = _integer(detail["change_index"])
        if index < 1 or index in grouped[iid]:
            raise ValueError("duplicate or invalid change_index")
        change = {
            k: v
            for k, v in detail.items()
            if k not in ("intervention_id", "change_index")
        }
        change["sentence_id"] = _integer(change["sentence_id"])
        grouped[iid][index] = change
    for iid, details in grouped.items():
        if sorted(details) != list(range(1, len(details) + 1)):
            raise ValueError(f"non-contiguous change_index for {iid}")
        by_id[iid]["changes"] = [details[i] for i in sorted(details)]
    return rows


def apply_intervention(example: dict, row: dict) -> dict:
    """Validate the WHOLE group first, then apply to a fresh original-context copy."""
    errors = _row_errors(example, row, require_approved=True)
    if errors:
        raise ValueError("; ".join(errors))
    modified = copy.deepcopy(example)
    for change in row["changes"]:
        doc, target = _target(modified, change["doc_id"], change["sentence_id"])
        if row["intervention_type"] in ("Deletion", "Control"):
            doc["sentences"] = [
                s for s in doc["sentences"] if s["sentence_id"] != target["sentence_id"]
            ]
        else:
            target["text"] = change["modified_sentence"]
    return modified


def unique_nonsensical(rows: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Return copied representative rows and every ID's representative ID.

    Only Nonsensical rows collapse: the question ID and exact sorted tuples
    (doc_id, sentence_id, original_sentence, modified_sentence) define an
    effect. Anchors, reasons, approval metadata and edit order are ignored.
    The first annotation is the representative. All other types retain
    their individual identities and input order. Input IDs must be unique.
    Grouping is not validation or authorization to execute the annotations.
    """
    unique, aliases, effects = [], {}, {}
    for row in rows:
        iid = row["intervention_id"]
        if iid in aliases:
            raise ValueError(f"duplicate intervention_id: {iid}")
        representative = iid
        if row["intervention_type"] == "Nonsensical":
            edits = tuple(
                sorted(
                    (
                        change["doc_id"],
                        change["sentence_id"],
                        change["original_sentence"],
                        change["modified_sentence"],
                    )
                    for change in row["changes"]
                )
            )
            effect = (row["question_id"], edits)
            representative = effects.setdefault(effect, iid)
        aliases[iid] = representative
        if representative == iid:
            unique.append(copy.deepcopy(row))
    return unique, aliases


def deduplicate_results(
    results: list[dict], annotations: list[dict], value_fields: tuple[str, ...]
) -> list[dict]:
    """Count each canonical NS effect once, rejecting conflicting values.

    Results are flat mappings with intervention_id and the requested metric
    fields. They must describe a single comparable run; call separately per
    model/answer/configuration. Unknown IDs and missing metric fields fail
    rather than silently dropping data. Values use exact Python equality.

    Output order follows the first occurrence of each effect in results.
    Metadata comes from the representative result when available, otherwise
    the first available alias. Each copied output has the canonical ID and
    alias_ids listing every annotation ID in its group, in annotation order
    (including aliases without a result). No result or annotation is mutated.
    """
    _, aliases = unique_nonsensical(annotations)
    provenance = {}
    for iid, canonical in aliases.items():
        provenance.setdefault(canonical, []).append(iid)
    fields = tuple(value_fields)
    selected, values = {}, {}
    for result in results:
        iid = result["intervention_id"]
        if iid not in aliases:
            raise ValueError(f"unknown intervention_id: {iid}")
        canonical = aliases[iid]
        metrics = tuple(result[field] for field in fields)
        if canonical in selected:
            for field, previous, current in zip(fields, values[canonical], metrics):
                if previous != current:
                    raise ValueError(
                        f"duplicate results disagree for {canonical}: {field}"
                    )
        else:
            selected[canonical] = result
            values[canonical] = metrics
        if iid == canonical:
            selected[canonical] = result
    output = []
    for canonical, result in selected.items():
        row = copy.deepcopy(result)
        row["intervention_id"] = canonical
        row["alias_ids"] = provenance[canonical]
        output.append(row)
    return output
