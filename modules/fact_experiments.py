"""Approved-only fact effects; preparing this module does not run interventions."""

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
from .interventions import (
    apply_intervention,
    read_annotations,
    validate_interventions,
    write_annotations,
)
from .scoring import BoundaryError, ContextOverflowError


def answer_targets(
    kind: str, y: str, gold: str, is_correct: bool, alternative: str = ""
) -> dict[str, str]:
    """Choose y, the gold answer for errors, and the CF-specific alternative."""
    if type(is_correct) is not bool:
        raise ValueError(
            "is_correct must be a reviewed boolean, not an automatic metric"
        )
    if kind not in ("Deletion", "Control", "Counterfactual", "Nonsensical"):
        raise ValueError("unknown intervention type")
    targets = {"y": y}
    if not is_correct:
        targets["y_star"] = gold
    if kind == "Counterfactual":
        if not isinstance(alternative, str) or not alternative.strip():
            raise ValueError("Counterfactual requires a reviewed alternative answer")
        targets["y_prime"] = alternative
    return targets


def score_delta(original: dict, modified: dict) -> float:
    """Return modified minus original summed answer log probability."""
    a, b = (original["sum_logprob"], modified["sum_logprob"])
    if a is None or b is None or (not all((math.isfinite(x) for x in (a, b)))):
        raise ValueError(
            "delta requires finite original/modified sum log probabilities"
        )
    return b - a


def evaluate_fact_intervention(
    example: dict,
    row: dict,
    baseline: dict,
    is_correct: bool,
    runner: Any,
    cache: DiskCache,
    *,
    confirmed: bool = False,
) -> dict:
    """Independent modified-minus-original effects; y original is reused verbatim."""
    if confirmed is not True:
        raise PermissionError(
            "Fact intervention annotations have not been explicitly confirmed"
        )
    modified = apply_intervention(example, row)
    if (
        baseline["question_id"] != example["question_id"]
        or baseline["question"] != example["question"]
        or baseline["gold_answer"] != example["gold_answer"]
    ):
        raise ValueError("baseline/example identity differs")
    if baseline["identity"]["runner"] != runner.identity:
        raise ValueError("baseline model/scoring identity differs; unsafe score reuse")
    targets = answer_targets(
        row["intervention_type"],
        baseline["model_answer"],
        example["gold_answer"],
        is_correct,
        row["alternative_answer"],
    )

    def score(documents: list[dict], answer: str) -> dict:
        payload = {
            "question": example["question"],
            "documents": documents,
            "answer": answer,
        }
        result = cache.get("score", payload)
        if result is None:
            try:
                result = runner.score_answer(example["question"], documents, answer)
            except (BoundaryError, ContextOverflowError) as exc:
                result = {
                    "sum_logprob": None,
                    "score_status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            cache.put("score", payload, result)
        return result

    values = {}
    for role, answer in targets.items():
        original = (
            baseline["scoring"] if role == "y" else score(example["documents"], answer)
        )
        changed = score(modified["documents"], answer)
        values[role] = {
            "answer": answer,
            "original": original,
            "modified": changed,
            "delta": score_delta(original, changed)
            if original.get("sum_logprob") is not None
            and changed.get("sum_logprob") is not None
            else None,
        }
    regeneration = None
    if row["intervention_type"] in ("Counterfactual", "Nonsensical"):
        payload = {
            "question": example["question"],
            "documents": modified["documents"],
            "generation_config": dict(getattr(runner, "config", {})),
            "do_sample": False,
            "num_beams": 1,
        }
        regeneration = cache.get("fact_generation", payload)
        if regeneration is None:
            regeneration = runner.generate(example["question"], modified["documents"])
            cache.put("fact_generation", payload, regeneration)
    return {
        "question_id": example["question_id"],
        "intervention_id": row["intervention_id"],
        "intervention_type": row["intervention_type"],
        "is_correct": is_correct,
        "n_changes": row["n_changes"],
        "n_documents_changed": row["n_documents_changed"],
        "values": values,
        "regeneration": regeneration,
        "regeneration_diagnostics": regeneration_diagnostics(
            baseline, regeneration, [d["doc_id"] for d in example["documents"]]
        )
        if regeneration
        else None,
    }


def regeneration_diagnostics(
    original: dict, generated: dict, valid_source_ids: list[str]
) -> dict:
    from .answers import answer_metrics, parse_response

    parsed = parse_response(generated["raw_response"], valid_source_ids)
    answer = parsed["model_answer"]
    result = dict(parsed)
    for name, target in (
        ("original", original["model_answer"]),
        ("gold", original["gold_answer"]),
    ):
        metrics = answer_metrics(answer, target)
        result.update(
            {
                f"exact_match_to_{name}": metrics["exact_match"],
                f"f1_to_{name}": metrics["f1"],
            }
        )
    old = set(original["sources"])
    new = set(parsed["sources"])
    if (
        parsed["json_status"] != "ok"
        or parsed["invalid_source_ids"]
        or (not old.issubset(set(valid_source_ids)))
    ):
        result.update(
            citation_change_status="invalid_sources",
            citation_jaccard=None,
            citations_added=None,
            citations_removed=None,
        )
    else:
        result.update(
            citation_change_status="ok",
            citation_jaccard=len(old & new) / len(old | new) if old | new else None,
            citations_added=sorted(new - old),
            citations_removed=sorted(old - new),
        )
    return result


def fact_effect_rows(results: list[dict], annotations: list[dict]) -> list[dict]:
    """One observation per unique effect/answer role; no NS alternative is invented."""
    from .interventions import deduplicate_results

    unique = deduplicate_results(results, annotations, ("values",))
    rows = []
    for result in unique:
        for role, value in result["values"].items():
            a = value["original"].get("mean_logprob")
            b = value["modified"].get("mean_logprob")
            rows.append(
                {
                    **{
                        k: result[k]
                        for k in (
                            "question_id",
                            "intervention_id",
                            "intervention_type",
                            "is_correct",
                            "n_changes",
                            "n_documents_changed",
                        )
                    },
                    "answer_role": role,
                    "answer": value["answer"],
                    "delta": value["delta"],
                    "original_sum_logprob": value["original"].get("sum_logprob"),
                    "modified_sum_logprob": value["modified"].get("sum_logprob"),
                    "original_token_count": value["original"].get("token_count"),
                    "modified_token_count": value["modified"].get("token_count"),
                    "delta_mean_token": b - a
                    if a is not None and b is not None
                    else None,
                    "alias_ids": result["alias_ids"],
                }
            )
    return rows


def aggregate_fact_results(
    results: list[dict], annotations: list[dict], *, stratify_scale: bool = False
) -> list[dict]:
    from .reporting import question_balanced_summary

    groups = ("intervention_type", "answer_role")
    if stratify_scale:
        groups += ("n_changes", "n_documents_changed")
    return question_balanced_summary(
        fact_effect_rows(results, annotations), "delta", groups
    )


LOG = logging.getLogger(__name__)


def run_fact_pipeline(
    config_path: str | Path,
    sample_path: str | Path,
    baseline_path: str | Path,
    review_path: str | Path | None,
    annotations_path: str | Path,
    output_dir: str | Path,
    *,
    runner: Any = None,
    shared_cache_dir: str | Path | None = None,
) -> list[dict]:
    """Run the frozen independent edits with a validated execution copy of annotations."""
    paths = {
        k: Path(v)
        for k, v in [
            ("config", config_path),
            ("sample", sample_path),
            ("baseline", baseline_path),
            ("review", review_path),
            ("annotations", annotations_path),
        ]
    }
    paths["changes"] = paths["annotations"].with_name("changes.csv")
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()}
    sample = read_jsonl(sample_path)
    baseline = read_jsonl(baseline_path)
    reviewed = load_reviewed_answers(review_path, baseline)
    if [q["question_id"] for q in sample] != [r["question_id"] for r in baseline]:
        raise ValueError("baseline/sample order differs")
    if any(r.get("sample_sha256") != hashes["sample"] for r in baseline):
        raise ValueError("baseline source context hash differs")
    annotations = read_annotations(annotations_path)
    errors = validate_interventions(sample, annotations)
    if errors:
        raise ValueError("invalid annotations: " + "; ".join(errors))
    if any(str(r["approved"]).strip().lower() == "false" for r in annotations):
        raise PermissionError(
            "Explicitly rejected annotations cannot be authorized implicitly"
        )
    execution = copy.deepcopy(annotations)
    for r in execution:
        r["approved"] = "true"
    errors = validate_interventions(sample, execution, require_approved=True)
    if errors:
        raise ValueError("execution snapshot invalid: " + "; ".join(errors))
    if runner is None:
        from .model import ModelRunner

        runner = ModelRunner(json.loads(paths["config"].read_text()))
    if any(r["identity"]["runner"] != runner.identity for r in baseline):
        raise ValueError("baseline/scoring identity mismatch")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "pipeline_version": 1,
        "runner": runner.identity,
        "generation_config": dict(getattr(runner, "config", {})),
        "inputs": hashes,
    }
    manifest_path = out / "manifest.json"
    if (
        manifest_path.exists()
        and json.loads(manifest_path.read_text())["identity"] != identity
    ):
        raise ValueError(
            "existing fact run has different provenance; choose a different output directory"
        )
    if not (out / "execution_annotations/interventions.csv").exists():
        write_annotations(out / "execution_annotations/interventions.csv", execution)
    cache = DiskCache(shared_cache_dir or out / ".cache", runner.identity)
    records = DiskCache(out / "records", identity)
    byq = {r["question_id"]: r for r in sample}
    byb = {r["question_id"]: r for r in baseline}
    labels = {r["question_id"]: r["is_correct"] for r in reviewed}
    for r in baseline:
        q = byq[r["question_id"]]
        cache.put(
            "score",
            {
                "question": q["question"],
                "documents": q["documents"],
                "answer": r["model_answer"],
            },
            r["scoring"],
        )
    rows = []
    manifest = {
        "identity": identity,
        "source_annotations_unchanged": True,
        "requested_count": len(execution),
        "completed_count": 0,
        "status": "running",
    }
    write_json(manifest_path, manifest)
    for row in execution:
        value = records.get("intervention", row)
        if value is None:
            qid = row["question_id"]
            value = evaluate_fact_intervention(
                byq[qid], row, byb[qid], labels[qid], runner, cache, confirmed=True
            )
            value["alias_ids"] = [row["intervention_id"]]
            records.put("intervention", row, value)
        rows.append(value)
        write_json(out / "interventions.jsonl", rows, jsonl=True)
        manifest.update(completed_count=len(rows))
        write_json(manifest_path, manifest)
        LOG.info("Fact %s/%s %s", len(rows), len(execution), row["intervention_id"])
    write_json(out / "summary.json", aggregate_fact_results(rows, execution))
    write_json(
        out / "summary_by_scale.json",
        aggregate_fact_results(rows, execution, stratify_scale=True),
    )
    flat = fact_effect_rows(rows, execution)
    write_json(out / "effects.jsonl", flat, jsonl=True)
    manifest.update(
        status="complete_with_target_errors"
        if any(r["delta"] is None for r in flat)
        else "complete",
        target_count=len(flat),
        target_errors=sum(r["delta"] is None for r in flat),
        regenerations=sum(r["regeneration"] is not None for r in rows),
        fact_interventions_run=True,
    )
    write_json(manifest_path, manifest)
    return rows
