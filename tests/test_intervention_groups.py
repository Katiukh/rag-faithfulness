"""Identical NS effects count once, including when aggregating old results."""

import copy

import pytest

from modules.interventions import deduplicate_results, unique_nonsensical


def ns(iid="ns-a", question="q1"):
    return {
        "intervention_id": iid,
        "question_id": question,
        "intervention_type": "Nonsensical",
        "supporting_fact_id": "fact-a",
        "anchor_doc_id": "D1",
        "anchor_sentence_id": 0,
        "approved": "",
        "changes": [
            {
                "doc_id": "D1",
                "sentence_id": 0,
                "original_sentence": "First.",
                "modified_sentence": "Triangle.",
                "reason": "Anchor.",
            },
            {
                "doc_id": "D2",
                "sentence_id": 1,
                "original_sentence": "Second.",
                "modified_sentence": "Triangle again.",
                "reason": "Repeated.",
            },
        ],
    }


def test_same_effect_across_anchors_and_change_order_retains_first_without_mutation():
    first, alias = ns(), ns("ns-b")
    alias.update(supporting_fact_id="fact-b", anchor_doc_id="D2", anchor_sentence_id=1)
    alias["changes"].reverse()
    alias["changes"][0]["reason"] = "Different rationale."
    rows = [first, alias]
    before = copy.deepcopy(rows)
    unique, aliases = unique_nonsensical(rows)
    assert unique == [before[0]]
    assert aliases == {"ns-a": "ns-a", "ns-b": "ns-a"}
    assert rows == before
    unique[0]["changes"][0]["modified_sentence"] = "Output-only edit."
    assert rows == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("doc_id", "D3"),
        ("sentence_id", 2),
        ("original_sentence", "Different original."),
        ("modified_sentence", "Triangle. "),
    ],
)
def test_exact_effect_includes_every_target_and_sentence_field(field, value):
    different = ns("ns-b")
    different["changes"][0][field] = value
    unique, aliases = unique_nonsensical([ns(), different])
    assert [r["intervention_id"] for r in unique] == ["ns-a", "ns-b"]
    assert aliases == {"ns-a": "ns-a", "ns-b": "ns-b"}


def test_questions_and_all_non_ns_rows_remain_separate():
    rows = [ns(), ns("other-question", "q2")]
    for kind in ("Deletion", "Counterfactual", "Control"):
        rows.extend(
            [
                {**ns(f"{kind}-a"), "intervention_type": kind},
                {**ns(f"{kind}-b"), "intervention_type": kind},
            ]
        )
    unique, aliases = unique_nonsensical(rows)
    assert unique == rows
    assert aliases == {r["intervention_id"]: r["intervention_id"] for r in rows}


def test_aggregation_counts_effect_once_and_retains_alias_provenance():
    annotations = [ns(), ns("ns-b"), ns("ns-c", "q2")]
    results = [
        {"intervention_id": "ns-b", "score": -2.0, "metadata": {"source": "alias"}},
        {"intervention_id": "ns-a", "score": -2.0, "metadata": {"source": "canonical"}},
        {"intervention_id": "ns-c", "score": -3.0},
    ]
    before = copy.deepcopy((results, annotations))
    output = deduplicate_results(results, annotations, ["score"])
    assert output == [
        {
            "intervention_id": "ns-a",
            "score": -2.0,
            "metadata": {"source": "canonical"},
            "alias_ids": ["ns-a", "ns-b"],
        },
        {"intervention_id": "ns-c", "score": -3.0, "alias_ids": ["ns-c"]},
    ]
    output[0]["metadata"]["source"] = "Output-only edit."
    assert (results, annotations) == before


def test_aggregation_accepts_alias_only_result_and_preserves_non_ns():
    control = {**ns("control"), "intervention_type": "Control"}
    output = deduplicate_results(
        [
            {"intervention_id": "ns-b", "score": 1},
            {"intervention_id": "control", "score": 1},
        ],
        [ns(), ns("ns-b"), control],
        ["score"],
    )
    assert output == [
        {"intervention_id": "ns-a", "score": 1, "alias_ids": ["ns-a", "ns-b"]},
        {"intervention_id": "control", "score": 1, "alias_ids": ["control"]},
    ]


def test_aggregation_rejects_disagreement_in_any_requested_metric():
    with pytest.raises(ValueError, match="disagree.*mean"):
        deduplicate_results(
            [
                {"intervention_id": "ns-a", "sum": -2, "mean": -1},
                {"intervention_id": "ns-b", "sum": -2, "mean": -2},
            ],
            [ns(), ns("ns-b")],
            ["sum", "mean"],
        )


def test_unknown_result_ids_and_duplicate_annotation_ids_are_rejected():
    with pytest.raises(ValueError, match="unknown intervention_id"):
        deduplicate_results(
            [{"intervention_id": "missing", "score": 1}], [ns()], ["score"]
        )
    with pytest.raises(ValueError, match="duplicate intervention_id"):
        unique_nonsensical([ns(), ns()])


def test_empty_inputs_produce_empty_groups():
    assert unique_nonsensical([]) == ([], {})
    assert deduplicate_results([], [], ["score"]) == []
