from modules.reporting import paired_effects, question_effects


def test_deletion_comparison_uses_one_mean_per_question_and_no_zero_for_missing():
    flat = [
        dict(
            question_id="a",
            intervention_type="Deletion",
            answer_role="y",
            is_correct=True,
            delta=v,
            n_changes=1,
            n_documents_changed=1,
        )
        for v in [0.0, 2.0]
    ]
    flat += [
        dict(
            question_id="a",
            intervention_type="Control",
            answer_role="y",
            is_correct=True,
            delta=4.0,
            n_changes=1,
            n_documents_changed=1,
        )
    ]
    flat += [
        dict(
            question_id="b",
            intervention_type=t,
            answer_role="y",
            is_correct=False,
            delta=v,
            n_changes=1,
            n_documents_changed=1,
        )
        for t, v in [("Deletion", None), ("Control", 3.0)]
    ]
    grouped = question_effects(flat)
    assert (
        next(
            r
            for r in grouped
            if r["question_id"] == "a" and r["intervention_type"] == "Deletion"
        )["delta"]
        == 1
    )
    pairs = paired_effects(flat, "Deletion", "Control")
    assert len(pairs) == 1 and pairs[0]["difference"] == -3


def test_question_effects_normalizes_each_fact_before_averaging():
    flat = [
        dict(
            question_id="a",
            intervention_type="Deletion",
            answer_role="y",
            is_correct=True,
            delta=v,
            delta_mean_token=w,
            n_changes=1,
            n_documents_changed=1,
        )
        for v, w in [(2.0, 0.5), (6.0, 1.5)]
    ]
    row = question_effects(flat)[0]
    assert row["delta"] == 4.0
    assert row["delta_mean_token"] == 1.0
