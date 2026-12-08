import pytest

from modules.fact_experiments import answer_targets, score_delta


@pytest.mark.parametrize(
    "kind,correct,roles",
    [
        ("Deletion", True, {"y"}),
        ("Control", True, {"y"}),
        ("Nonsensical", True, {"y"}),
        ("Counterfactual", True, {"y", "y_prime"}),
        ("Deletion", False, {"y", "y_star"}),
        ("Control", False, {"y", "y_star"}),
        ("Nonsensical", False, {"y", "y_star"}),
        ("Counterfactual", False, {"y", "y_star", "y_prime"}),
    ],
)
def test_manual_correctness_controls_delta_targets(kind, correct, roles):
    actual = answer_targets(kind, "model", "gold", correct, "alternative")
    assert set(actual) == roles
    assert actual["y"] == "model"
    if "y_star" in actual:
        assert actual["y_star"] == "gold"
    if "y_prime" in actual:
        assert actual["y_prime"] == "alternative"


def test_delta_sign_and_missing_alternative_are_explicit():
    assert score_delta({"sum_logprob": -5}, {"sum_logprob": -2}) == 3
    assert score_delta({"sum_logprob": -2}, {"sum_logprob": -5}) == -3
    with pytest.raises(ValueError):
        answer_targets("Counterfactual", "m", "g", False, "")
    with pytest.raises(ValueError):
        answer_targets("Deletion", "m", "g", "false")


def test_approval_gates_reject_before_model_access():
    from modules.fact_experiments import evaluate_fact_intervention

    with pytest.raises(PermissionError):
        evaluate_fact_intervention({}, {}, {}, False, object(), object())


@pytest.mark.parametrize(
    "kind,expected_calls,regenerate",
    [
        ("Deletion", 3, 0),
        ("Control", 3, 0),
        ("Nonsensical", 3, 1),
        ("Counterfactual", 5, 1),
    ],
)
def test_y_baseline_is_reused_and_regeneration_only_cf_ns(
    tmp_path, kind, expected_calls, regenerate
):
    from test_interventions import build_rows, fixture

    from modules.cache import DiskCache
    from modules.fact_experiments import evaluate_fact_intervention

    sample, edits, scenarios = fixture()
    ex = sample[0]
    row = next(
        r
        for r in build_rows(sample, edits, scenarios)
        if r["intervention_type"] == kind
    )
    row["approved"] = "true"

    class Runner:
        identity = {"model": "synthetic-test"}

        def __init__(self):
            self.calls = []
            self.generations = 0

        def score_answer(self, q, docs, answer):
            self.calls.append((docs, answer))
            return {"sum_logprob": -2.0, "score_status": "ok"}

        def generate(self, q, docs):
            self.generations += 1
            return {"raw_response": "{}"}

    runner = Runner()
    baseline = {
        "question_id": ex["question_id"],
        "question": ex["question"],
        "gold_answer": ex["gold_answer"],
        "model_answer": "wrong answer",
        "sources": ["D1"],
        "scoring": {"sum_logprob": -5.0},
        "identity": {"runner": runner.identity},
    }
    cache = DiskCache(tmp_path, runner.identity)
    result = evaluate_fact_intervention(
        ex, row, baseline, False, runner, cache, confirmed=True
    )
    assert len(runner.calls) == expected_calls and runner.generations == regenerate
    assert result["values"]["y"]["delta"] == 3.0
    assert result["values"]["y"]["original"] == baseline["scoring"]
    assert set(result["values"]) == (
        {"y", "y_star", "y_prime"} if kind == "Counterfactual" else {"y", "y_star"}
    )
    row["approved"] = ""
    with pytest.raises(ValueError, match="approved"):
        evaluate_fact_intervention(
            ex, row, baseline, False, runner, cache, confirmed=True
        )
    assert len(runner.calls) == expected_calls


def test_regeneration_diagnostics_keep_invalid_sources_and_measure_answer_change():
    from modules.fact_experiments import regeneration_diagnostics

    old = {"model_answer": "wrong", "gold_answer": "right", "sources": ["D1"]}
    actual = regeneration_diagnostics(
        old, {"raw_response": '{"answer":"right","sources":["D2","D9"]}'}, ["D1", "D2"]
    )
    assert actual["model_answer"] == "right" and actual["invalid_source_ids"] == ["D9"]
    assert actual["exact_match_to_original"] == 0 and actual["exact_match_to_gold"] == 1
    assert actual["citation_change_status"] == "invalid_sources"
    good = regeneration_diagnostics(
        old, {"raw_response": '{"answer":"right","sources":["D2"]}'}, ["D1", "D2"]
    )
    assert (
        good["citation_jaccard"] == 0
        and good["citations_added"] == ["D2"]
        and good["citations_removed"] == ["D1"]
    )


def test_textual_false_does_not_authorize_execution():
    from modules.fact_experiments import evaluate_fact_intervention

    with pytest.raises(PermissionError):
        evaluate_fact_intervention(
            {}, {}, {}, False, object(), object(), confirmed="false"
        )


def test_unsupported_gold_keeps_other_roles_and_regeneration(tmp_path):
    from test_interventions import build_rows, fixture

    from modules.cache import DiskCache
    from modules.fact_experiments import evaluate_fact_intervention
    from modules.scoring import BoundaryError

    sample, edits, scenarios = fixture()
    ex = sample[0]
    row = next(
        r
        for r in build_rows(sample, edits, scenarios)
        if r["intervention_type"] == "Counterfactual"
    )
    row["approved"] = "true"

    class Runner:
        identity = {"model": "synthetic-test"}
        config = {"max_new_tokens": 10}

        def __init__(self):
            self.generations = 0

        def score_answer(self, q, docs, answer):
            if answer == ex["gold_answer"]:
                raise BoundaryError("quoted gold")
            return {"sum_logprob": -2.0, "score_status": "ok"}

        def generate(self, q, docs):
            self.generations += 1
            return {"raw_response": '{"answer":"new","sources":["D1"]}'}

    runner = Runner()
    baseline = {
        "question_id": ex["question_id"],
        "question": ex["question"],
        "gold_answer": ex["gold_answer"],
        "model_answer": "wrong",
        "sources": ["D1"],
        "scoring": {"sum_logprob": -5.0},
        "identity": {"runner": runner.identity},
    }
    cache = DiskCache(tmp_path, runner.identity)
    result = evaluate_fact_intervention(
        ex, row, baseline, False, runner, cache, confirmed=True
    )
    assert result["values"]["y_star"]["delta"] is None
    assert (
        result["values"]["y"]["delta"] == 3
        and result["values"]["y_prime"]["delta"] == 0
    )
    assert (
        result["regeneration_diagnostics"]["model_answer"] == "new"
        and runner.generations == 1
    )
    runner.config["max_new_tokens"] = 20
    evaluate_fact_intervention(ex, row, baseline, False, runner, cache, confirmed=True)
    assert runner.generations == 2


def test_fact_results_flatten_roles_and_balance_questions():
    from modules.fact_experiments import aggregate_fact_results, fact_effect_rows

    annotations = [
        {
            "intervention_id": i,
            "intervention_type": "Deletion",
            "question_id": q,
            "changes": [],
        }
        for i, q in [("a1", "a"), ("a2", "a"), ("b1", "b")]
    ]
    results = [
        {
            "intervention_id": i,
            "intervention_type": "Deletion",
            "question_id": q,
            "is_correct": label,
            "n_changes": 1,
            "n_documents_changed": 1,
            "values": {
                "y": {
                    "answer": "x",
                    "delta": v,
                    "original": {"sum_logprob": -10},
                    "modified": {"sum_logprob": v - 10},
                }
            },
        }
        for i, q, label, v in [
            ("a1", "a", True, 0),
            ("a2", "a", True, 2),
            ("b1", "b", False, 9),
        ]
    ]
    flat = fact_effect_rows(results, annotations)
    assert len(flat) == 3 and {r["answer_role"] for r in flat} == {"y"}
    group = next(
        r
        for r in aggregate_fact_results(results, annotations)
        if r["subgroup"] == "all"
    )
    assert (
        group["mean"] == 5
        and group["n_questions"] == 2
        and group["n_observations"] == 3
    )
