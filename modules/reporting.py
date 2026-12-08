"""Small, model-free helpers for the saved-results research notebook."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from numbers import Real
from pathlib import Path

from .answers import answer_metrics
from .fact_experiments import aggregate_fact_results, fact_effect_rows


def question_balanced_summary(
    rows: list[dict], value_key: str, group_keys: tuple[str, ...] = ()
) -> list[dict]:
    """Average observations within question, then give questions equal weight.

    Report both counts: intervention counts must not silently become question
    counts. Missing/nonfinite values do not become zero. Input rows are never
    mutated; each question must have consistent manual correctness labels.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    labels = {}
    for row in rows:
        qid = row["question_id"]
        label = row["is_correct"]
        if type(label) is not bool:
            raise ValueError("is_correct must be a reviewed boolean")
        if qid in labels and labels[qid] != label:
            raise ValueError(f"inconsistent correctness for {qid}")
        labels[qid] = label
        value = row.get(value_key)
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            continue
        key = tuple(row[k] for k in group_keys)
        for subgroup in ("all", "correct" if label else "wrong"):
            grouped[(key, subgroup)][qid].append(float(value))
    output = []
    for (key, subgroup), questions in sorted(grouped.items()):
        question_means = [sum(v) / len(v) for v in questions.values()]
        output.append(
            {
                **dict(zip(group_keys, key)),
                "subgroup": subgroup,
                "n_questions": len(questions),
                "n_observations": sum(map(len, questions.values())),
                "mean": sum(question_means) / len(question_means),
                "median": statistics.median(question_means),
                "std": statistics.pstdev(question_means),
                "min": min(question_means),
                "max": max(question_means),
            }
        )
    return output


def scalar_metrics(mapping: dict, prefix: str = "") -> dict[str, float | None]:
    """Flatten numeric scalar leaves, retaining metric paths and undefined None."""
    output = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            output.update(scalar_metrics(value, name))
        elif value is None or (isinstance(value, Real) and not isinstance(value, bool)):
            output[name] = value
    return output


def metric_summary(results: list[dict]) -> list[dict]:
    """Summarize attached per-question metrics without mixing subgroup weights."""
    rows = []
    for result in results:
        for metric, value in scalar_metrics(result["metrics"]).items():
            # D1 in different questions is not the same explanatory feature.
            if ".attributions." in metric:
                continue
            rows.append(
                {
                    "question_id": result["question_id"],
                    "is_correct": result["is_correct"],
                    "metric": metric,
                    "value": value,
                }
            )
    return question_balanced_summary(rows, "value", ("metric",))


def question_effects(flat: list[dict]) -> list[dict]:
    """Average finite effects within each question, intervention kind and answer role."""
    groups = defaultdict(list)
    for r in flat:
        v = r["delta"]
        if v is not None and math.isfinite(v):
            groups[(r["question_id"], r["intervention_type"], r["answer_role"])].append(
                r
            )
    out = []
    for rows in groups.values():
        row = {
            **rows[0],
            "delta": math.fsum(r["delta"] for r in rows) / len(rows),
            "n_effects": len(rows),
        }
        vals = [r.get("delta_mean_token") for r in rows]
        row["delta_mean_token"] = (
            math.fsum(vals) / len(vals)
            if all(v is not None and math.isfinite(v) for v in vals)
            else None
        )
        out.append(row)
    return out


def paired_effects(
    flat: list[dict], left: str, right: str, role: str = "y"
) -> list[dict]:
    """Join question-level effects before taking paired differences."""
    rows = question_effects(flat)
    lookup = {
        (r["question_id"], r["intervention_type"], r["answer_role"]): r for r in rows
    }
    out = []
    for r in rows:
        other = lookup.get((r["question_id"], right, role))
        if (
            r["intervention_type"] == left
            and r["answer_role"] == role
            and other is not None
        ):
            out.append(
                {
                    "question_id": r["question_id"],
                    "is_correct": r["is_correct"],
                    "left": left,
                    "right": right,
                    "answer_role": role,
                    "left_delta": r["delta"],
                    "right_delta": other["delta"],
                    "difference": r["delta"] - other["delta"],
                    "n_changes": r["n_changes"],
                    "n_documents_changed": r["n_documents_changed"],
                    "left_delta_mean_token": r.get("delta_mean_token"),
                    "right_delta_mean_token": other.get("delta_mean_token"),
                    "difference_mean_token": r["delta_mean_token"]
                    - other["delta_mean_token"]
                    if r.get("delta_mean_token") is not None
                    and other.get("delta_mean_token") is not None
                    else None,
                }
            )
    return out


def regeneration_rows(results: list[dict], annotations: list[dict]) -> list[dict]:
    """Describe saved CF/NS generations without inferring semantic correctness."""
    byid = {r["intervention_id"]: r for r in annotations}
    out = []
    for r in results:
        if r["regeneration"] is None:
            continue
        d = r["regeneration_diagnostics"]
        valid_answer = isinstance(d["model_answer"], str)
        cf_alt = byid[r["intervention_id"]]["alternative_answer"]
        out.append(
            {
                "question_id": r["question_id"],
                "intervention_id": r["intervention_id"],
                "intervention_type": r["intervention_type"],
                "is_correct": r["is_correct"],
                "json_status": d["json_status"],
                "model_answer": d["model_answer"],
                "sources": d["sources"],
                "invalid_source_ids": d["invalid_source_ids"],
                "answer_changed": 1 - d["exact_match_to_original"]
                if valid_answer
                else None,
                "matches_original_gold": d["exact_match_to_gold"]
                if valid_answer
                else None,
                "matches_cf_alternative": answer_metrics(d["model_answer"], cf_alt)[
                    "exact_match"
                ]
                if valid_answer and r["intervention_type"] == "Counterfactual"
                else None,
                "citations_changed": float(
                    bool(d["citations_added"] or d["citations_removed"])
                )
                if d["citation_change_status"] == "ok"
                else None,
                "citation_jaccard": d["citation_jaccard"],
                "truncated": r["regeneration"].get("truncated", False),
                "n_changes": r["n_changes"],
                "n_documents_changed": r["n_documents_changed"],
            }
        )
    return out


def save_fact_reports(
    output_dir: str | Path, annotations: list[dict]
) -> dict[str, list[dict]]:
    """Export question-balanced and paired tables from saved fact results."""
    out = Path(output_dir)
    results = [
        json.loads(l) for l in (out / "interventions.jsonl").read_text().splitlines()
    ]
    flat = fact_effect_rows(results, annotations)
    perq = question_effects(flat)
    regen = regeneration_rows(results, annotations)
    paired = [
        p
        for role in ("y", "y_star", "y_prime")
        for left, right in [("Deletion", "Control"), ("Counterfactual", "Nonsensical")]
        for p in paired_effects(flat, left, right, role)
    ]
    summaries = aggregate_fact_results(results, annotations)
    scale = aggregate_fact_results(results, annotations, stratify_scale=True)
    normalized = question_balanced_summary(
        flat, "delta_mean_token", ("intervention_type", "answer_role")
    )
    gen_summary = []
    for metric in (
        "answer_changed",
        "matches_original_gold",
        "matches_cf_alternative",
        "citations_changed",
        "citation_jaccard",
    ):
        gen_summary.extend(
            {**r, "metric": metric}
            for r in question_balanced_summary(regen, metric, ("intervention_type",))
        )
    paired_summary = question_balanced_summary(
        paired, "difference", ("left", "right", "answer_role")
    )
    frames = {
        "effects": flat,
        "question_effects": perq,
        "summary": summaries,
        "summary_by_scale": scale,
        "summary_mean_token": normalized,
        "regenerations": regen,
        "regeneration_summary": gen_summary,
        "paired_comparisons": paired,
        "paired_summary": paired_summary,
    }
    from .data import write_json

    write_json(out / "effects.jsonl", flat, jsonl=True)
    for name, rows in frames.items():
        (out / (name + ".json")).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with (out / (name + ".csv")).open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                w = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_ALL)
                w.writeheader()
                for r in rows:
                    w.writerow(
                        {
                            k: json.dumps(v, ensure_ascii=False)
                            if isinstance(v, (dict, list))
                            else v
                            for k, v in r.items()
                        }
                    )
    return frames


CF_CATEGORIES = (
    "matches_alternative",
    "retains_original",
    "other_answer",
    "insufficient_information",
)


NS_CATEGORIES = (
    "retains_original",
    "repeats_nonsense",
    "insufficient_or_contradictory",
    "other_answer",
)


def export_regenerations_review(
    path: str | Path,
    results: list[dict],
    sample: list[dict],
    baseline: list[dict],
    annotations: list[dict],
) -> Path:
    """Export review rows without overwriting existing human annotations."""
    byq = {r["question_id"]: r for r in sample}
    byb = {r["question_id"]: r for r in baseline}
    bya = {r["intervention_id"]: r for r in annotations}
    rows = []
    for r in results:
        if r["regeneration"] is None:
            continue
        q = byq[r["question_id"]]
        b = byb[r["question_id"]]
        a = bya[r["intervention_id"]]
        d = r["regeneration_diagnostics"]
        alt = (
            a["alternative_answer"]
            if r["intervention_type"] == "Counterfactual"
            else ""
        )
        row = {
            "question_id": q["question_id"],
            "question": q["question"],
            "intervention_type": r["intervention_type"],
            "original_is_correct": r["is_correct"],
            "original_answer": b["model_answer"],
            "gold_answer": q["gold_answer"],
            "counterfactual_answer": alt,
            "changed_sentences": json.dumps(a["changes"], ensure_ascii=False),
            "new_answer": d["model_answer"],
            "original_sources": json.dumps(b["sources"], ensure_ascii=False),
            "new_sources": json.dumps(d["sources"], ensure_ascii=False),
        }
        for name, target in [
            ("original", b["model_answer"]),
            ("gold", q["gold_answer"]),
            ("alternative", alt),
        ]:
            metrics = (
                answer_metrics(d["model_answer"], target)
                if name != "alternative" or alt
                else {"exact_match": None, "f1": None}
            )
            row[f"auto_em_to_{name}"] = metrics["exact_match"]
            row[f"auto_f1_to_{name}"] = metrics["f1"]
        categories = CF_CATEGORIES if alt else NS_CATEGORIES
        row.update(
            allowed_behavior_categories=" | ".join(categories),
            manual_behavior="",
            manual_matches_original="",
            manual_matches_gold="",
            manual_matches_alternative="" if alt else "not_applicable",
            manual_repeats_nonsense="" if not alt else "not_applicable",
            manual_insufficient_information="",
            manual_comment="",
        )
        rows.append(row)
    if (
        len(rows) != 100
        or len({(r["question_id"], r["intervention_type"]) for r in rows}) != 100
    ):
        raise ValueError("Expected exactly 100 unique question/scenario regenerations")
    path = Path(path)
    # Preserve user-entered labels on repeated execution; reject stale inputs.
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            existing = list(csv.DictReader(f))
        expected = {(r["question_id"], r["intervention_type"]): r for r in rows}
        if len(existing) != 100:
            raise ValueError("Review CSV coverage changed")
        for old in existing:
            new = expected.pop((old["question_id"], old["intervention_type"]))
            for k, v in new.items():
                if not k.startswith("manual_") and old[k] != (
                    "" if v is None else str(v)
                ):
                    raise ValueError(f"Review CSV has stale source data: {k}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    return path
