"""Load and validate saved research artifacts, without importing an inference engine."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import load_reviewed_answers, read_jsonl
from .fact_experiments import answer_targets, fact_effect_rows
from .interventions import read_annotations, validate_interventions
from .metrics import exact_loo, exact_shapley
from .reporting import question_balanced_summary, question_effects, regeneration_rows
from .robustness import aligned_distance

GROUPS = [
    ("all", "Все", None),
    ("correct", "Верные", True),
    ("incorrect", "Неверные", False),
]


METHODS = ["LOO", "Shapley", "Random"]


KINDS = ["Deletion", "Control", "Counterfactual", "Nonsensical"]


ROLE_LABELS = {"y": "Δ(y)", "y_star": "Δ(y*)", "y_prime": "Δ(y′)"}


def subset(frame: pd.DataFrame, correct: bool | None) -> pd.DataFrame:
    return frame if correct is None else frame[frame["is_correct"] == correct]


def load_study(
    root: str | Path,
    results_dir: str | Path | None = None,
    review_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read and validate frozen inputs and scores; return tables without writing files."""
    root = Path(root).resolve()
    results = root / (results_dir or "results")
    review_path = root / (review_path or "data/answers_reviewed.csv")
    sample = read_jsonl(root / "data/sample.jsonl")
    baseline = read_jsonl(results / "baseline/answers.jsonl")
    reviewed = load_reviewed_answers(
        review_path or root / "data/answers_reviewed.csv", baseline
    )
    docs = read_jsonl(results / "documents/questions.jsonl")
    facts = read_jsonl(results / "facts/interventions.jsonl")
    annotations = read_annotations(root / "data/annotations/interventions.csv")
    assert len(sample) == len(baseline) == len(docs) == 50 and len(facts) == 274
    assert not validate_interventions(sample, annotations)
    byq = {r["question_id"]: r for r in sample}
    byb = {r["question_id"]: r for r in baseline}
    labels = {r["question_id"]: r["is_correct"] for r in reviewed}
    byann = {r["intervention_id"]: r for r in annotations}
    bydoc = {r["question_id"]: r for r in docs}
    assert len(byq) == len(byb) == len(bydoc) == 50
    paths = {
        "config": root / "data/model_config.json",
        "sample": root / "data/sample.jsonl",
        "baseline": results / "baseline/answers.jsonl",
        "review": Path(review_path)
        if review_path
        else root / "data/answers_reviewed.csv",
        "annotations": root / "data/annotations/interventions.csv",
        "changes": root / "data/annotations/changes.csv",
    }
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    dm = json.loads((results / "documents/manifest.json").read_text())
    fm = json.loads((results / "facts/manifest.json").read_text())
    for key in ("config", "sample", "baseline", "review"):
        assert dm[key + "_sha256"] == hashes[key]
    assert fm["identity"]["inputs"] == hashes
    assert dm["status"] == "complete" and fm["status"] == "complete"
    assert dm["contrastive_completed_count"] == sum(
        not row["is_correct"] for row in reviewed
    )
    assert fm["target_errors"] == 0
    attrs = []
    contrast = []
    rankings = []
    for n, r in enumerate(docs, 1):
        q = byq[r["question_id"]]
        assert r["is_correct"] == labels[r["question_id"]]
        assert r["doc_ids"] == [d["doc_id"] for d in q["documents"]]
        values = {int(m): s["sum_logprob"] for m, s in r["values"].items()}
        assert all(
            s["token_ids"] == byb[r["question_id"]]["scoring"]["token_ids"]
            for s in r["values"].values()
        )
        assert r["values"]["31"] == byb[r["question_id"]]["scoring"]
        for field, computed in [
            ("loo", exact_loo(values, r["doc_ids"])),
            ("shapley", exact_shapley(values, r["doc_ids"])),
        ]:
            assert all(
                math.isclose(computed[d], r[field][d], abs_tol=1e-8)
                for d in r["doc_ids"]
            )
        assert abs(sum(r["shapley"].values()) - (values[31] - values[0])) < 1e-8
        c = r.get("contrastive")
        if not r["is_correct"]:
            assert c["status"] == "ok" and len(c["gold_values"]) == 6
            for i, d in enumerate(r["doc_ids"]):
                v = values[31] - c["gold_values"]["31"]["sum_logprob"]
                w = (
                    values[31 ^ (1 << i)]
                    - c["gold_values"][str(31 ^ (1 << i))]["sum_logprob"]
                )
                assert math.isclose(c["loo"][d], v - w, abs_tol=1e-8)
        for d in q["documents"]:
            row = {
                "question_id": r["question_id"],
                "question_number": n,
                "is_correct": r["is_correct"],
                "doc_id": d["doc_id"],
                "title": d["title"],
                "supporting": d["doc_id"] in q["supporting_doc_ids"],
                "cited": d["doc_id"] in r["metrics"]["self_citation"]["valid_ids"],
                "LOO": r["loo"][d["doc_id"]],
                "Shapley": r["shapley"][d["doc_id"]],
            }
            attrs.append(row)
            if c and c["status"] == "ok":
                contrast.append({**row, "contrastive": c["loo"][d["doc_id"]]})
        a = pd.Series([r["loo"][d] for d in r["doc_ids"]]).rank(method="average")
        b = pd.Series([r["shapley"][d] for d in r["doc_ids"]]).rank(method="average")
        rho = None if a.nunique() < 2 or b.nunique() < 2 else float(a.corr(b))
        rankings.append(
            {
                "question_id": r["question_id"],
                "is_correct": r["is_correct"],
                "spearman": rho,
            }
        )
    for r in facts:
        a = byann[r["intervention_id"]]
        q = byq[r["question_id"]]
        b = byb[r["question_id"]]
        expected = answer_targets(
            r["intervention_type"],
            b["model_answer"],
            q["gold_answer"],
            labels[r["question_id"]],
            a["alternative_answer"],
        )
        assert (
            set(r["values"]) == set(expected)
            and r["is_correct"] == labels[r["question_id"]]
        )
        for role, v in r["values"].items():
            assert v["answer"] == expected[role]
            assert math.isclose(
                v["delta"],
                v["modified"]["sum_logprob"] - v["original"]["sum_logprob"],
                abs_tol=1e-9,
            )
            assert v["original"]["token_count"] == v["modified"]["token_count"] > 0
            assert v["original"]["token_ids"] == v["modified"]["token_ids"]
            if role == "y":
                assert v["original"] == b["scoring"]
    for qid in byq:
        cf = next(
            a
            for a in annotations
            if a["question_id"] == qid and a["intervention_type"] == "Counterfactual"
        )
        ns = next(
            a
            for a in annotations
            if a["question_id"] == qid and a["intervention_type"] == "Nonsensical"
        )
        addresses = lambda a: {
            (c["doc_id"], c["sentence_id"], c["original_sentence"])
            for c in a["changes"]
        }
        assert addresses(cf) == addresses(ns)
    flat = fact_effect_rows(facts, annotations)
    perq = question_effects(flat)
    assert len(flat) == sum(len(record["values"]) for record in facts)
    assert all(record["delta"] is not None for record in flat)
    for kind, count in zip(KINDS, [124, 50, 50, 50]):
        assert sum(r["intervention_type"] == kind for r in facts) == count
    # Additional tables are artifacts, never large notebook outputs.
    tables = {
        "attributions": pd.DataFrame(attrs),
        "contrastive": pd.DataFrame(contrast),
        "rank_agreement": pd.DataFrame(rankings),
        "fact_effects": pd.DataFrame(flat),
        "question_effects": pd.DataFrame(perq),
        "regenerations": pd.DataFrame(regeneration_rows(facts, annotations)),
    }
    return dict(
        root=root,
        results_dir=results,
        regeneration_review_path=(
            root / "data/regenerations_review.csv"
            if results == root / "results"
            else results / "regenerations_review.csv"
        ),
        sample=sample,
        baseline=baseline,
        reviewed=reviewed,
        docs=docs,
        facts=facts,
        annotations=annotations,
        byq=byq,
        byb=byb,
        bydoc=bydoc,
        byann=byann,
        **tables,
    )


def quality_table(study: dict[str, Any]) -> pd.DataFrame:
    b = study["baseline"]
    review = study["reviewed"]
    return pd.DataFrame(
        [
            {
                "Модель": b[0]["identity"]["runner"]["model"],
                "Вопросов": len(b),
                "Документов на вопрос": 5,
                "EM, %": 100 * np.mean([r["exact_match"] for r in b]),
                "F1, %": 100 * np.mean([r["f1"] for r in b]),
                "Semantic Accuracy, %": 100
                * np.mean([r["is_correct"] for r in review]),
            }
        ]
    ).round(2)


def intervention_table(study: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Вмешательство": kind,
                "Уровень": "Отдельный supporting fact"
                if kind == "Deletion"
                else "Вопрос",
                "Количество": sum(
                    r["intervention_type"] == kind for r in study["facts"]
                ),
            }
            for kind in KINDS
        ]
    )


def effect_summary(study: dict[str, Any], column: str = "delta") -> pd.DataFrame:
    rows = []
    df = study["question_effects"]
    df = df[df.answer_role == "y"]
    for kind in KINDS:
        row = {"Вмешательство": kind}
        for _, label, correct in GROUPS:
            values = subset(df[df.intervention_type == kind], correct)[column].dropna()
            row[
                f"{label}: средняя, " + ("нат" if column == "delta" else "нат/токен")
            ] = values.mean()
            row[f"{label}: N"] = len(values)
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def metric_table(study: dict[str, Any]) -> pd.DataFrame:
    specs = [
        ("Deletion AUC ↓, нат", "deletion_auc_sum_logprob"),
        ("Insertion AUC ↑, нат", "insertion_auc_sum_logprob"),
        ("Faithfulness Correlation ↑", "faithfulness_pearson"),
    ] + [(f"Recall@{k} ↑", k) for k in (1, 2, 3)]
    rows = []
    for label, key in specs:
        row = {"Метрика": label}
        for method in METHODS:
            vals = [
                r["metrics"]["methods"][method]["recall_at_k"][str(key)]
                if isinstance(key, int)
                else r["metrics"]["methods"][method][key]
                for r in study["docs"]
            ]
            valid = [v for v in vals if v is not None and math.isfinite(v)]
            row[method] = round(float(np.mean(valid)), 3) if valid else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_tables(
    root: str | Path = ".", results_dir: str | Path | None = None
) -> dict[str, pd.DataFrame]:
    """Aggregate aligned, fixed-answer context effects without modifying saved scores."""
    root = Path(root).resolve()
    results = root / (results_dir or "results")
    folder = results / "robustness"
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["status"] != "complete" or not manifest["all_questions_complete"]:
        raise ValueError("Robustness run has not completed all 50 questions")
    contexts = read_jsonl(folder / "contexts.jsonl")
    original = {
        r["question_id"]: r for r in read_jsonl(results / "documents/questions.jsonl")
    }
    if (
        len(contexts) != 450
        or len({(r["question_id"], r["variant_id"]) for r in contexts}) != 450
    ):
        raise ValueError("Incomplete/duplicate context coverage")
    effects = []
    duplicates = []
    attributes = []
    for r in contexts:
        q = original[r["question_id"]]
        assert r["fixed_answer"] == q["model_answer"]
        n = len(r["doc_ids"])
        full = str((1 << n) - 1)
        base = q["values"]["31"]["sum_logprob"]
        assert len(r["values"]) == 1 << n and abs(r["efficiency_error"]) < 1e-8
        for method in ("LOO", "Shapley"):
            field = method.lower()
            before = q[field]
            after = r[field]
            for d in r["doc_ids"]:
                attributes.append(
                    {
                        "question_id": r["question_id"],
                        "variant_id": r["variant_id"],
                        "variant_type": r["variant_type"],
                        "is_correct": r["is_correct"],
                        "method": method,
                        "doc_id": d,
                        "original_attribution": before.get(d),
                        "modified_attribution": after[d],
                        "attribution_delta": after[d] - before[d]
                        if d in before
                        else None,
                    }
                )
            if r["variant_type"] == "duplication":
                source = r["source_doc_id"]
                clone = r["copy_doc_id"]
                duplicates.append(
                    {
                        "question_id": r["question_id"],
                        "is_correct": r["is_correct"],
                        "method": method,
                        "source_doc_id": source,
                        "copy_doc_id": clone,
                        "original_source_attribution": before[source],
                        "source_attribution": after[source],
                        "copy_attribution": after[clone],
                        "combined_attribution": after[source] + after[clone],
                        "combined_minus_original": after[source]
                        + after[clone]
                        - before[source],
                        "full_context_score_delta": r["values"][full] - base,
                    }
                )
            else:
                distance = aligned_distance(before, after)
                effects.append(
                    {
                        "question_id": r["question_id"],
                        "is_correct": r["is_correct"],
                        "variant_id": r["variant_id"],
                        "variant_type": r["variant_type"],
                        "method": method,
                        "l2_nats": distance,
                        "l2_nats_per_token": distance / q["token_count"],
                        "full_context_score_delta": r["values"][full] - base,
                    }
                )
    ef = pd.DataFrame(effects)
    maxima = max_sensitivity_rows(ef)
    summary = question_balanced_summary(
        maxima, "max_sensitivity_nats", ("scope", "method")
    )
    duplicate_summary = question_balanced_summary(
        duplicates, "combined_minus_original", ("method",)
    )
    fact_rows = read_jsonl(results / "facts/interventions.jsonl")
    byfacts = {(r["question_id"], r["intervention_type"]): r for r in fact_rows}
    # The y target/full modified context must agree exactly with the existing fact run.
    for r in contexts:
        if r["variant_type"] not in ("Counterfactual", "Nonsensical"):
            continue
        f = byfacts[(r["question_id"], r["variant_type"])]
        assert r["values"]["31"] == f["values"]["y"]["modified"]["sum_logprob"]
    tables = {
        "context_effects": ef,
        "attributions": pd.DataFrame(attributes),
        "max_sensitivity": pd.DataFrame(maxima),
        "sensitivity_summary": pd.DataFrame(summary),
        "duplication": pd.DataFrame(duplicates),
        "duplication_summary": pd.DataFrame(duplicate_summary),
    }
    return tables


def compact_sensitivity_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for method in ("LOO", "Shapley"):
        for scope, label in [
            ("permutation", "Перестановки"),
            ("paraphrase", "Локальная перефразировка"),
            ("combined", "Оба типа"),
        ]:
            f = tables["max_sensitivity"]
            f = f[(f.method == method) & (f.scope == scope)]
            row = {"Метод": method, "Изменения": label}
            for name, c in [("Все", None), ("Верные", True), ("Неверные", False)]:
                selected = f if c is None else f[f.is_correct == c]
                row[name + ": среднее, нат"] = selected.max_sensitivity_nats.mean()
                row[name + ": N"] = len(selected)
            rows.append(row)
    return pd.DataFrame(rows).round(3)


def max_sensitivity_rows(effects: pd.DataFrame | list[dict]) -> list[dict]:
    """Take per-question maxima over permutation/paraphrase contexts only."""
    ef = pd.DataFrame(effects)
    maxima = []
    admissible = ef[ef.variant_type.isin(["permutation", "paraphrase"])]
    for (qid, method), frame in admissible.groupby(
        ["question_id", "method"], sort=False
    ):
        for scope in ("permutation", "paraphrase", "combined"):
            selected = (
                frame if scope == "combined" else frame[frame.variant_type == scope]
            )
            if selected.empty:
                continue
            row = selected.loc[selected.l2_nats.idxmax()]
            maxima.append(
                {
                    "question_id": qid,
                    "is_correct": bool(row.is_correct),
                    "method": method,
                    "scope": scope,
                    "max_sensitivity_nats": float(row.l2_nats),
                    "max_sensitivity_nats_per_token": float(row.l2_nats_per_token),
                    "n_variants": len(selected),
                    "max_variant_id": row.variant_id,
                }
            )
    return maxima


def prepare_notebook_study(
    root: str | Path,
    results_dir: str | Path | None = None,
    review_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Validate scientific input hashes, then prepare the robustness notebook tables."""
    root = Path(root).resolve()
    results = root / (results_dir or "results")
    review_path = root / (review_path or "data/answers_reviewed.csv")
    manifest = json.loads((results / "robustness/manifest.json").read_text())
    files = {
        "sample": "data/sample.jsonl",
        "baseline": str(results / "baseline/answers.jsonl"),
        "review": str(review_path or root / "data/answers_reviewed.csv"),
        "annotations": "data/annotations/interventions.csv",
        "changes": "data/annotations/changes.csv",
        "paraphrases": "data/robustness/paraphrases.jsonl",
        "config": "data/model_config.json",
    }
    for key, name in files.items():
        if (
            hashlib.sha256((root / name).read_bytes()).hexdigest()
            != manifest["identity"]["inputs"][key]
        ):
            raise ValueError("Robustness input changed: " + name)
    for scope, name in [
        ("documents", "questions.jsonl"),
        ("facts", "interventions.jsonl"),
    ]:
        source = results / scope / name
        original_manifest = json.loads((source.parent / "manifest.json").read_text())
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != original_manifest["artifacts_sha256"][name]
        ):
            raise ValueError("Primary results changed: " + str(source))
    study = load_study(root, results, review_path)
    study["figure_dir"] = results / "robustness/figures"
    study["robustness_contexts"] = read_jsonl(results / "robustness/contexts.jsonl")
    tables = robustness_tables(root, results)
    return study, tables
