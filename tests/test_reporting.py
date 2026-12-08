import pytest

from modules.reporting import metric_summary, question_balanced_summary


def test_questions_have_equal_weight_and_subgroups_keep_their_denominators():
    rows = [dict(question_id="a", is_correct=True, delta=v, type="NS") for v in (1, 3)]
    rows += [dict(question_id="b", is_correct=False, delta=10, type="NS")]
    summary = {
        r["subgroup"]: r for r in question_balanced_summary(rows, "delta", ("type",))
    }
    assert summary["all"]["mean"] == 6
    assert summary["all"]["n_questions"] == 2
    assert summary["all"]["n_observations"] == 3
    assert summary["correct"]["mean"] == 2
    assert summary["wrong"]["mean"] == 10


def test_undefined_metrics_are_excluded_and_counted_separately_from_zero():
    results = [
        dict(
            question_id=q, is_correct=True, metrics={"methods": {"LOO": {"pearson": v}}}
        )
        for q, v in [("a", None), ("b", 0), ("c", float("nan"))]
    ]
    summary = metric_summary(results)
    assert len(summary) == 2
    assert all(r["mean"] == 0 and r["n_questions"] == 1 for r in summary)


def test_inconsistent_manual_labels_are_rejected():
    with pytest.raises(ValueError, match="inconsistent correctness"):
        question_balanced_summary(
            [dict(question_id="a", is_correct=x, value=1) for x in (True, False)],
            "value",
        )


def test_spread_and_median_are_of_equally_weighted_question_means():
    rows = [dict(question_id="a", is_correct=True, value=x) for x in [0, 2]]
    rows += [dict(question_id="b", is_correct=False, value=9)]
    result = next(
        r for r in question_balanced_summary(rows, "value") if r["subgroup"] == "all"
    )
    assert result["mean"] == result["median"] == 5
    assert result["std"] == 4 and result["min"] == 1 and result["max"] == 9
