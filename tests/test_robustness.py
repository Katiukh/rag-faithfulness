import copy

import pytest

from modules.cache import DiskCache
from modules.robustness import (
    aligned_distance,
    coalition_attributions,
    duplicate_variant,
    evaluate_context,
    paraphrase_variant,
    position_variants,
)


def example():
    return {
        "question_id": "q",
        "question": "Q?",
        "gold_answer": "gold",
        "supporting_doc_ids": ["D2"],
        "supporting_facts": [{"doc_id": "D2", "sentence_id": 0, "text": "Fact."}],
        "documents": [
            {
                "doc_id": f"D{i}",
                "title": f"T{i}",
                "sentences": [
                    {"sentence_id": 0, "text": "Fact." if i == 2 else "Other."}
                ],
            }
            for i in range(1, 6)
        ],
    }


def test_exact_shapley_for_six_documents_including_duplicate_substitutes():
    ids = [f"D{i}" for i in range(1, 7)]
    vals = {m: float(bool(m & 1 or m & 32)) + 2 * bool(m & 2) for m in range(64)}
    a = coalition_attributions(vals, ids)
    assert a["loo"]["D1"] == a["loo"]["D6"] == 0
    assert a["shapley"]["D1"] == a["shapley"]["D6"] == 0.5
    assert a["shapley"]["D2"] == 2
    assert abs(a["efficiency_error"]) < 1e-12


def test_alignment_is_by_document_id_not_position_and_rejects_dimension_change():
    assert aligned_distance({"D1": 1.0, "D2": 4.0}, {"D2": 4.0, "D1": 1.0}) == 0
    assert aligned_distance({"D1": 1.0, "D2": 4.0}, {"D2": 0.0, "D1": 4.0}) == 5
    with pytest.raises(ValueError):
        aligned_distance({"D1": 1.0}, {"D1": 1.0, "D6": 2.0})


def test_contexts_are_independent_preserve_ids_and_only_rewrite_selected_sentence():
    q = example()
    before = copy.deepcopy(q)
    variants = position_variants(q)
    assert (
        len(variants) == 5
        and len({tuple(d["doc_id"] for d in v["documents"]) for v in variants}) == 5
    )
    for v in variants:
        assert {d["doc_id"] for d in v["documents"]} == {
            d["doc_id"] for d in q["documents"]
        }
    dup = duplicate_variant(q)
    assert dup["documents"][-1]["doc_id"] == "D6"
    assert {k: v for k, v in dup["documents"][-1].items() if k != "doc_id"} == {
        k: v for k, v in q["documents"][1].items() if k != "doc_id"
    }
    p = paraphrase_variant(
        q,
        {
            "doc_id": "D2",
            "sentence_id": 0,
            "original_sentence": "Fact.",
            "modified_sentence": "Same meaning.",
        },
    )
    assert p["documents"][1]["sentences"][0]["text"] == "Same meaning."
    assert q == before
    with pytest.raises(ValueError):
        paraphrase_variant(
            q,
            {
                "doc_id": "D2",
                "sentence_id": 0,
                "original_sentence": "Wrong",
                "modified_sentence": "Same.",
            },
        )


def test_cached_context_keeps_fixed_answer_and_resume_per_subset(tmp_path):
    class Runner:
        identity = {"model": "fake"}
        calls = []

        def score_answer(self, q, docs, answer):
            self.calls.append((q, [d["doc_id"] for d in docs], answer))
            return {
                "sum_logprob": float(sum(int(d["doc_id"][1:]) for d in docs)),
                "score_status": "ok",
            }

    r = Runner()
    cache = DiskCache(tmp_path, r.identity)
    q = example()
    result = evaluate_context(q["question"], q["documents"], "fixed y", r, cache)
    assert len(r.calls) == 32 and all(a == "fixed y" for _, _, a in r.calls)
    assert result["loo"]["D2"] == 2
    assert (
        evaluate_context(q["question"], q["documents"], "fixed y", r, cache) == result
    )
    assert len(r.calls) == 32
    # Reverse order must reuse singleton/empty contexts but not conflate ordered pairs.
    evaluate_context(q["question"], list(reversed(q["documents"])), "fixed y", r, cache)
    assert len(r.calls) == 58


def test_duplicate_added_to_end_matches_original_document_except_identity():
    q = example()
    v = duplicate_variant(q)
    assert v["source_doc_id"] == "D2" and v["copy_doc_id"] == "D6"
    assert [x["doc_id"] for x in v["documents"][:5]] == ["D1", "D2", "D3", "D4", "D5"]
    # Keeping copies as separate players splits the substitute's Shapley contribution.
    ids = [d["doc_id"] for d in v["documents"]]
    game = {m: float(bool(m & 2 or m & 32)) for m in range(64)}
    a = coalition_attributions(game, ids)
    assert a["shapley"]["D2"] + a["shapley"]["D6"] == 1
    assert a["loo"]["D2"] == a["loo"]["D6"] == 0


def test_cyclic_orders_balance_positions_with_original():
    q = example()
    orders = [q["documents"]] + [
        v["documents"]
        for v in position_variants(q)
        if v["variant_id"].startswith("rotate")
    ]
    for doc in q["documents"]:
        assert sorted(
            next(i for i, d in enumerate(ds) if d["doc_id"] == doc["doc_id"])
            for ds in orders
        ) == list(range(5))


def test_max_sensitivity_excludes_false_and_nonsensical_contexts():
    from modules.analysis import max_sensitivity_rows

    effects = [
        {
            "question_id": "q",
            "method": "LOO",
            "is_correct": False,
            "variant_type": kind,
            "variant_id": str(i),
            "l2_nats": v,
            "l2_nats_per_token": v / 2,
        }
        for i, (kind, v) in enumerate(
            [
                ("permutation", 1.0),
                ("permutation", 4.0),
                ("paraphrase", 3.0),
                ("Counterfactual", 100.0),
                ("Nonsensical", 200.0),
            ]
        )
    ]
    rows = {r["scope"]: r for r in max_sensitivity_rows(effects)}
    assert rows["combined"]["max_sensitivity_nats"] == 4
    assert rows["combined"]["max_sensitivity_nats_per_token"] == 2
    assert rows["combined"]["n_variants"] == 3
    assert rows["paraphrase"]["max_sensitivity_nats"] == 3


def test_pipeline_rejects_nonpositive_limit_before_loading_anything(tmp_path):
    from modules.robustness import run_robustness

    with pytest.raises(ValueError, match="limit"):
        run_robustness(tmp_path, limit=0)


def test_pipeline_resume_keeps_main_notebook_and_never_generates(tmp_path):
    import csv
    import hashlib
    import json
    from pathlib import Path

    from modules.data import read_jsonl
    from modules.interventions import read_annotations, write_annotations
    from modules.robustness import run_robustness

    repo = Path(__file__).resolve().parents[1]
    q = read_jsonl(repo / "data/sample.jsonl")[0]
    b = read_jsonl(repo / "results/baseline/answers.jsonl")[0]
    b["identity"] = {"runner": {"model": "fake"}}
    p = tmp_path / "data/sample.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(q) + "\n")
    b["sample_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    def write(name, obj, jsonl=False):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj) + ("\n" if jsonl else ""))

    write("results/baseline/answers.jsonl", b, True)
    write("data/model_config.json", {"model": "fake"})
    write("notebooks/experiments.ipynb", {"must": "stay unchanged"})
    with (repo / "data/answers_reviewed.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        review = next(csv.DictReader(f))
    with (tmp_path / "data/answers_reviewed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(review))
        w.writeheader()
        w.writerow(review)
    annotations = [
        a
        for a in read_annotations(repo / "data/annotations/interventions.csv")
        if a["question_id"] == q["question_id"]
    ]
    write_annotations(tmp_path / "data/annotations/interventions.csv", annotations)
    para = read_jsonl(repo / "data/robustness/paraphrases.jsonl")[0]
    write("data/robustness/paraphrases.jsonl", para, True)
    primary = read_jsonl(repo / "results/documents/questions.jsonl")[0]
    write("results/documents/questions.jsonl", primary, True)

    class Runner:
        identity = {"model": "fake"}
        calls = 0

        def score_answer(self, question, docs, answer):
            assert answer == b["model_answer"]
            self.calls += 1
            return {"sum_logprob": -float(len(docs)), "score_status": "ok"}

        def generate(self, *args):
            raise AssertionError("No regeneration allowed")

    runner = Runner()
    before = (tmp_path / "notebooks/experiments.ipynb").read_bytes()
    first = run_robustness(tmp_path, runner=runner)
    count = runner.calls
    assert len(first) == 9 and count > 0
    second = run_robustness(tmp_path, runner=runner)
    assert first == second and runner.calls == count
    assert (tmp_path / "notebooks/experiments.ipynb").read_bytes() == before
