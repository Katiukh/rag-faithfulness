"""Synthetic records test data integrity only; they are not experiment data."""

import copy

import pytest
from helpers import build_reviewed_sample, build_sample, select_documents


def record(qid="q1"):
    return {
        "id": qid,
        "question": "Where?",
        "answer": "Alpha",
        "type": "bridge",
        "level": "hard",
        "context": {
            "title": ["Alpha", "Beta", "Other1", "Other2", "Other3", "Other4"],
            "sentences": [
                ["  Original α. ", "Bridge fact.", "A secondary detail."],
                ["Answer fact.", "Unrelated detail."],
                ["Distractor one."],
                ["Distractor two."],
                ["Distractor three."],
                ["Distractor four."],
            ],
        },
        "supporting_facts": {"title": ["Alpha", "Alpha", "Beta"], "sent_id": [0, 1, 0]},
    }


def test_sample_keeps_all_facts_two_supports_and_three_distractors():
    source = record()
    untouched = copy.deepcopy(source)
    sample, rejected = build_sample([source], sample_size=1)
    assert rejected == []
    assert source == untouched
    ex = sample[0]
    assert [d["doc_id"] for d in ex["documents"]] == ["D1", "D2", "D3", "D4", "D5"]
    by_title = {d["title"]: d for d in ex["documents"]}
    assert {"Alpha", "Beta"} <= by_title.keys()
    assert by_title["Alpha"]["sentences"] == [
        {"sentence_id": 0, "text": "  Original α. "},
        {"sentence_id": 1, "text": "Bridge fact."},
        {"sentence_id": 2, "text": "A secondary detail."},
    ]
    assert len(ex["supporting_facts"]) == 3
    assert len({sf["supporting_fact_id"] for sf in ex["supporting_facts"]}) == 3
    assert len(ex["supporting_doc_ids"]) == 2
    for sf in ex["supporting_facts"]:
        doc = next(d for d in ex["documents"] if d["doc_id"] == sf["doc_id"])
        assert doc["title"] == sf["title"]
        assert doc["sentences"][sf["sentence_id"]]["text"] == sf["text"]


def test_seed_and_input_order_reproduce_selection():
    records = [record(f"q{i:02}") for i in range(20)]
    first, _ = build_sample(records, sample_size=8, seed=42)
    second, _ = build_sample(list(reversed(records)), sample_size=8, seed=42)
    # Original row indices are provenance and naturally change when input order changes.
    for rows in (first, second):
        for row in rows:
            row.pop("source_row_index")
    assert first == second
    other, _ = build_sample(records, sample_size=8, seed=43)
    assert [x["question_id"] for x in first] != [x["question_id"] for x in other]


@pytest.mark.parametrize(
    "mutation, reason",
    [
        (lambda r: r["supporting_facts"]["sent_id"].__setitem__(0, 999), "sentence"),
        (lambda r: r["supporting_facts"]["sent_id"].__setitem__(0, -1), "sentence"),
        (lambda r: r["context"]["title"].__setitem__(2, "Alpha"), "title"),
        (lambda r: r["supporting_facts"]["title"].__setitem__(2, "Missing"), "support"),
        (lambda r: r["supporting_facts"]["sent_id"].pop(), "length"),
        (lambda r: r["supporting_facts"]["title"].__setitem__(1, "Other1"), "two"),
    ],
)
def test_invalid_records_are_reported_without_silent_loss(mutation, reason):
    bad = record("bad")
    mutation(bad)
    sample, rejected = build_sample([bad, record("good")], sample_size=1)
    assert sample[0]["question_id"] == "good"
    assert len(rejected) == 1
    assert reason in rejected[0]["reason"]


def test_duplicate_question_ids_rejected_and_insufficient_sample_fails():
    with pytest.raises(ValueError, match="duplicate"):
        build_sample([record(), record()], sample_size=1)
    with pytest.raises(ValueError, match="eligible"):
        build_sample([record()], sample_size=50)


def test_subsetting_preserves_ids_and_original_order():
    ex, _ = build_sample([record()], sample_size=1)
    docs = select_documents(ex[0], ["D5", "D2"])
    assert [d["doc_id"] for d in docs] == ["D2", "D5"]
    assert docs == [ex[0]["documents"][1], ex[0]["documents"][4]]
    assert select_documents(ex[0], []) == []
    with pytest.raises(ValueError, match="unknown"):
        select_documents(ex[0], ["D6"])


def test_scalar_document_is_not_silently_split_into_character_sentences():
    bad = record("bad")
    bad["context"]["sentences"][0] = "Broken."
    sample, rejected = build_sample([bad, record("good")], sample_size=1)
    assert sample[0]["question_id"] == "good"
    assert len(rejected) == 1
    assert "list" in rejected[0]["reason"]


def test_reviewed_selection_preserves_order_and_original_source_indices():
    records = [record(f"q{i}") for i in range(4)]
    sample = build_reviewed_sample(records, ["q2", "q0"], seed=42)
    assert [r["question_id"] for r in sample] == ["q2", "q0"]
    assert [r["source_row_index"] for r in sample] == [2, 0]
    assert all(
        len(r["documents"]) == 5 and len(r["supporting_facts"]) == 3 for r in sample
    )
    with pytest.raises(ValueError, match="duplicate"):
        build_reviewed_sample(records, ["q2", "q2"], seed=42)
    with pytest.raises(ValueError, match="missing"):
        build_reviewed_sample(records, ["absent"], seed=42)


def test_authorized_question_refinement_changes_only_question_and_gold():
    from helpers import refine_questions

    sample, _ = build_sample([record()], sample_size=1)
    original = copy.deepcopy(sample)
    refinement = {
        "question_id": "q1",
        "original_question": "Where?",
        "original_gold_answer": "Alpha",
        "question": "Which method?",
        "gold_answer": "Hands",
        "reason": "User-authorized clarification.",
    }
    changed = refine_questions(sample, [refinement])
    expected = copy.deepcopy(sample)
    expected[0].update(question="Which method?", gold_answer="Hands")
    assert changed == expected
    assert sample == original
    with pytest.raises(ValueError, match="original question/gold"):
        refine_questions(changed, [refinement])
    with pytest.raises(ValueError, match="duplicate"):
        refine_questions(sample, [refinement, refinement])
    with pytest.raises(ValueError, match="unknown"):
        refine_questions(sample, [{**refinement, "question_id": "absent"}])
