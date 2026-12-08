"""Synthetic integrity tests; no synthetic experimental results."""

import copy
import csv

import pytest
from helpers import build_interventions, build_sample, select_control
from test_data import record

from modules.interventions import (
    FIELDS,
    apply_intervention,
    read_annotations,
    validate_interventions,
    write_annotations,
)


def fixture():
    sample, _ = build_sample([record()], sample_size=1)
    edits = []
    for sf in sample[0]["supporting_facts"]:
        target = {
            "doc_id": sf["doc_id"],
            "sentence_id": sf["sentence_id"],
            "original_sentence": sf["text"],
            "reason": "Primary fact.",
        }
        edits.append(
            {
                "supporting_fact_id": sf["supporting_fact_id"],
                "gold_supported": "unknown",
                "fact_redundant": "false",
                "counterfactual": {
                    "status": "candidate",
                    "alternative_answer": "Omega",
                    "comment": "The alternative is explicit.",
                    "changes": [
                        {**target, "modified_sentence": "A plausible alternative."}
                    ],
                },
                "nonsensical": {
                    "status": "candidate",
                    "alternative_answer": "",
                    "comment": "Wrong semantic type.",
                    "changes": [{**target, "modified_sentence": "A purple triangle."}],
                },
            }
        )
    return sample, edits, counterfactual_fixture(sample)


def counterfactual_fixture(sample):
    fact = sample[0]["supporting_facts"][0]
    return [
        {
            "question_id": sample[0]["question_id"],
            "status": "candidate",
            "alternative_answer": "Omega",
            "comment": "A distinct alternative follows.",
            "changes": [
                {
                    "doc_id": fact["doc_id"],
                    "sentence_id": fact["sentence_id"],
                    "original_sentence": fact["text"],
                    "modified_sentence": "A plausible alternative.",
                    "reason": "Question-level fact.",
                }
            ],
        }
    ]


def nonsensical_fixture(sample, scenarios):
    return [
        {
            **c,
            "alternative_answer": "",
            "changes": [
                {**v, "modified_sentence": "Three kilograms of silence."}
                for v in c["changes"]
            ],
        }
        for c in scenarios
    ]


def cf_row(rows):
    return next(r for r in rows if r["intervention_type"] == "Counterfactual")


def control_fixture(sample):
    pools = []
    for ex in sample:
        candidates = []
        for doc in ex["documents"]:
            if doc["title"] == "Alpha":
                candidates.append(
                    {
                        "doc_id": doc["doc_id"],
                        "sentence_id": 2,
                        "comment": "Unrelated detail.",
                    }
                )
            elif doc["title"] == "Beta":
                candidates.append(
                    {
                        "doc_id": doc["doc_id"],
                        "sentence_id": 1,
                        "comment": "Unrelated detail.",
                    }
                )
            else:
                candidates.append(
                    {
                        "doc_id": doc["doc_id"],
                        "sentence_id": 0,
                        "comment": "Irrelevant distractor.",
                    }
                )
        pools.append({"question_id": ex["question_id"], "candidates": candidates})
    return pools


def build_rows(sample, edits, counterfactuals):
    return build_interventions(
        sample,
        edits,
        controls=control_fixture(sample),
        counterfactuals=counterfactuals,
        nonsensicals=nonsensical_fixture(sample, counterfactuals),
        seed=42,
    )


def multi_fixture():
    sample, edits, counterfactuals = fixture()
    beta = next(d for d in sample[0]["documents"] if d["title"] == "Beta")
    counterfactuals[0]["changes"].append(
        {
            "doc_id": beta["doc_id"],
            "sentence_id": 0,
            "original_sentence": "Answer fact.",
            "modified_sentence": "A consistent alternative.",
            "reason": "Synchronize repeated evidence in a second document.",
        }
    )
    return sample, edits, counterfactuals


def test_two_variants_per_fact_and_two_question_interventions():
    sample, edits, counterfactuals = fixture()
    rows = build_rows(sample, edits, counterfactuals)
    assert len(rows) == 6
    assert len({r["intervention_id"] for r in rows}) == 6
    assert "alternative_determined" not in FIELDS
    assert all("alternative_determined" not in r and r["approved"] == "" for r in rows)
    assert validate_interventions(sample, rows) == []
    for sf in sample[0]["supporting_facts"]:
        group = [r for r in rows if r["supporting_fact_id"] == sf["supporting_fact_id"]]
        assert {r["intervention_type"] for r in group} == {"Deletion"}
    controls = [r for r in rows if r["intervention_type"] == "Control"]
    assert len(controls) == 1
    assert controls[0]["supporting_fact_id"] == ""
    assert controls[0]["anchor_doc_id"] == "" and controls[0]["fact_redundant"] == ""
    change = controls[0]["changes"][0]
    assert not any(
        (f["doc_id"], f["sentence_id"]) == (change["doc_id"], change["sentence_id"])
        for f in sample[0]["supporting_facts"]
    )


def test_atomic_multi_document_replacement_and_counts():
    sample, edits, counterfactuals = multi_fixture()
    ex = sample[0]
    original = copy.deepcopy(ex)
    row = cf_row(build_rows(sample, edits, counterfactuals))
    assert row["n_changes"] == 2
    assert row["n_documents_changed"] == 2
    changed = apply_intervention(ex, {**row, "approved": "true"})
    by_id = {d["doc_id"]: d for d in changed["documents"]}
    for change in row["changes"]:
        sentence = next(
            s
            for s in by_id[change["doc_id"]]["sentences"]
            if s["sentence_id"] == change["sentence_id"]
        )
        assert sentence["text"] == change["modified_sentence"]
    touched = {(c["doc_id"], c["sentence_id"]) for c in row["changes"]}
    for before, after in zip(ex["documents"], changed["documents"]):
        assert before["doc_id"] == after["doc_id"]
        assert [s["sentence_id"] for s in before["sentences"]] == [
            s["sentence_id"] for s in after["sentences"]
        ]
        for old, new in zip(before["sentences"], after["sentences"]):
            if (before["doc_id"], old["sentence_id"]) not in touched:
                assert old == new
    assert ex == original


def test_stale_second_target_rejects_entire_group_and_keeps_original():
    sample, edits, counterfactuals = multi_fixture()
    ex = sample[0]
    untouched = copy.deepcopy(ex)
    row = cf_row(build_rows(sample, edits, counterfactuals))
    row["approved"] = "true"
    row["changes"][1]["original_sentence"] = "Stale text."
    with pytest.raises(ValueError, match="original"):
        apply_intervention(ex, row)
    assert ex == untouched


def test_deletion_is_single_anchor_and_independent_from_replacement():
    sample, edits, counterfactuals = fixture()
    ex = sample[0]
    rows = build_rows(sample, edits, counterfactuals)
    deletion = rows[0]
    modified = apply_intervention(ex, {**deletion, "approved": "true"})
    doc = next(
        d for d in modified["documents"] if d["doc_id"] == deletion["anchor_doc_id"]
    )
    assert [s["sentence_id"] for s in doc["sentences"]] == [1, 2]
    other = apply_intervention(ex, {**cf_row(rows), "approved": "true"})
    doc = next(
        d for d in other["documents"] if d["doc_id"] == deletion["anchor_doc_id"]
    )
    assert [s["sentence_id"] for s in doc["sentences"]] == [0, 1, 2]


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda r: r.update(n_changes=99), "n_changes"),
        (lambda r: r.update(n_documents_changed=99), "n_documents_changed"),
        (lambda r: r["changes"].append(copy.deepcopy(r["changes"][0])), "duplicate"),
        (lambda r: r.update(alternative_answer=""), "alternative"),
        (lambda r: r.update(alternative_answer="Alpha"), "gold"),
        (
            lambda r: r["changes"][0].update(
                modified_sentence=r["changes"][0]["original_sentence"]
            ),
            "change",
        ),
    ],
)
def test_invalid_groups_rejected(mutation, message):
    sample, edits, counterfactuals = fixture()
    rows = build_rows(sample, edits, counterfactuals)
    mutation(cf_row(rows))
    assert any(message in e for e in validate_interventions(sample, rows))


def test_no_approval_and_unresolved_groups_cannot_be_applied():
    sample, edits, counterfactuals = fixture()
    rows = build_rows(sample, edits, counterfactuals)
    with pytest.raises(ValueError, match="approved"):
        apply_intervention(sample[0], rows[0])
    counterfactuals[0].update(
        status="unresolved",
        changes=[],
        alternative_answer="",
        comment="No justified alternate answer chain.",
    )
    rows = build_rows(sample, edits, counterfactuals)
    assert cf_row(rows)["n_changes"] == 0
    assert validate_interventions(sample, rows) == []
    with pytest.raises(ValueError, match="unresolved"):
        apply_intervention(sample[0], {**cf_row(rows), "approved": "true"})


def test_control_must_delete_one_non_support_sentence():
    sample, edits, counterfactuals = fixture()
    rows = build_rows(sample, edits, counterfactuals)
    control = next(r for r in rows if r["intervention_type"] == "Control")
    control["changes"] = copy.deepcopy(rows[0]["changes"])
    assert any("supporting" in e for e in validate_interventions(sample, rows))
    control["changes"] *= 2
    assert any("one" in e for e in validate_interventions(sample, rows))


def test_two_csv_roundtrip_and_existing_detail_table_preserved(tmp_path):
    sample, edits, counterfactuals = multi_fixture()
    rows = build_rows(sample, edits, counterfactuals)
    path = tmp_path / "interventions.csv"
    write_annotations(path, rows)
    assert read_annotations(path) == rows
    details = tmp_path / "changes.csv"
    details.write_text("human review in progress", encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_annotations(path, rows)
    assert details.read_text() == "human review in progress"
    assert path.read_bytes() == before


def test_orphan_detail_row_is_not_silently_discarded(tmp_path):
    sample, edits, counterfactuals = fixture()
    path = tmp_path / "interventions.csv"
    write_annotations(path, build_rows(sample, edits, counterfactuals))
    details = tmp_path / "changes.csv"
    with details.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        changes = list(reader)
    changes[0]["intervention_id"] = "missing"
    with details.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(changes)
    with pytest.raises(ValueError, match="unknown intervention"):
        read_annotations(path)


def test_question_and_fact_flags_consistent_ambiguous_examples_retained():
    sample, edits, counterfactuals = fixture()
    rows = build_rows(sample, edits, counterfactuals)
    assert len(rows) == 6
    assert all(r["gold_supported"] == "unknown" for r in rows)
    rows[0]["gold_supported"] = "false"
    cf_row(rows)["fact_redundant"] = "true"
    errors = validate_interventions(sample, rows)
    assert any("inconsistent gold_supported" in e for e in errors)
    assert any("Counterfactual must not" in e for e in errors)


def test_random_control_reproducible_across_pool_order_and_seeded():
    sample, _, _ = fixture()
    pool = control_fixture(sample)[0]["candidates"]
    first = select_control(sample[0], pool, seed=42)
    assert first == select_control(sample[0], list(reversed(pool)), seed=42)
    choices = {
        tuple(
            select_control(sample[0], pool, seed=s)[k]
            for k in ("doc_id", "sentence_id")
        )
        for s in range(10)
    }
    assert len(choices) > 1
    support = sample[0]["supporting_facts"][0]
    with pytest.raises(ValueError, match="supporting"):
        select_control(
            sample[0],
            [
                {
                    "doc_id": support["doc_id"],
                    "sentence_id": support["sentence_id"],
                    "comment": "This is not irrelevant.",
                }
            ],
            seed=42,
        )


def test_control_cardinality_and_no_fact_link_enforced():
    sample, edits, counterfactuals = fixture()
    rows = build_rows(sample, edits, counterfactuals)
    control = next(r for r in rows if r["intervention_type"] == "Control")
    rows.append(copy.deepcopy(control))
    assert any("one Control" in e for e in validate_interventions(sample, rows))
    rows.pop()
    control["supporting_fact_id"] = sample[0]["supporting_facts"][0][
        "supporting_fact_id"
    ]
    assert any("Control must not" in e for e in validate_interventions(sample, rows))


def test_incomplete_support_labels_keep_question_and_flag_all_variants():
    sample, edits, counterfactuals = fixture()
    for edit in edits:
        edit["supporting_annotation_complete"] = "false"
    rows = build_rows(sample, edits, counterfactuals)
    assert len(rows) == 6
    assert all(r["supporting_annotation_complete"] == "false" for r in rows)
    rows[0]["supporting_annotation_complete"] = "true"
    assert any(
        "inconsistent supporting_annotation_complete" in e
        for e in validate_interventions(sample, rows)
    )


def test_question_counterfactual_has_no_fact_binding_and_can_target_unlabeled_sentences():
    sample, edits, scenarios = fixture()
    alpha = next(d for d in sample[0]["documents"] if d["title"] == "Alpha")
    beta = next(d for d in sample[0]["documents"] if d["title"] == "Beta")
    scenarios[0]["changes"] = [
        {
            "doc_id": alpha["doc_id"],
            "sentence_id": 2,
            "original_sentence": "Irrelevant.",
            "modified_sentence": "A changed question-level fact.",
            "reason": "Non-supporting chain fact.",
        },
        {
            "doc_id": beta["doc_id"],
            "sentence_id": 1,
            "original_sentence": "Other.",
            "modified_sentence": "A synchronized question-level fact.",
            "reason": "Repeated non-supporting fact.",
        },
    ]
    # Use the actual immutable synthetic strings, without requiring an SF anchor.
    for change in scenarios[0]["changes"]:
        doc = next(d for d in sample[0]["documents"] if d["doc_id"] == change["doc_id"])
        change["original_sentence"] = next(
            s["text"]
            for s in doc["sentences"]
            if s["sentence_id"] == change["sentence_id"]
        )
    row = cf_row(build_rows(sample, edits, scenarios))
    assert row["intervention_id"] == sample[0]["question_id"] + ":Counterfactual"
    assert all(
        row[field] == ""
        for field in (
            "supporting_fact_id",
            "anchor_doc_id",
            "anchor_sentence_id",
            "supporting_sentence",
            "fact_redundant",
        )
    )
    changed = apply_intervention(sample[0], {**row, "approved": "true"})
    assert (
        next(
            s["text"]
            for d in changed["documents"]
            if d["doc_id"] == alpha["doc_id"]
            for s in d["sentences"]
            if s["sentence_id"] == 2
        )
        == "A changed question-level fact."
    )


@pytest.mark.parametrize("which", ["missing", "duplicate", "unknown"])
def test_counterfactual_scenario_coverage_is_strict(which):
    sample, edits, scenarios = fixture()
    if which == "missing":
        scenarios = []
    elif which == "duplicate":
        scenarios *= 2
    else:
        scenarios[0]["question_id"] = "unknown-question"
    with pytest.raises(ValueError, match="counterfactual"):
        build_rows(sample, edits, scenarios)


def test_counterfactual_cardinality_and_legacy_fact_binding_rejected():
    sample, edits, scenarios = fixture()
    rows = build_rows(sample, edits, scenarios)
    cf = cf_row(rows)
    assert any(
        "one Counterfactual" in e
        for e in validate_interventions(sample, rows + [copy.deepcopy(cf)])
    )
    assert any(
        "one Counterfactual" in e
        for e in validate_interventions(sample, [r for r in rows if r is not cf])
    )
    sf = sample[0]["supporting_facts"][0]
    cf.update(
        intervention_id=sf["supporting_fact_id"] + ":Counterfactual",
        supporting_fact_id=sf["supporting_fact_id"],
        anchor_doc_id=sf["doc_id"],
        anchor_sentence_id=sf["sentence_id"],
        supporting_sentence=sf["text"],
        fact_redundant="false",
    )
    errors = validate_interventions(sample, rows)
    assert any("Counterfactual must not" in e for e in errors)
    assert any("intervention_id" in e for e in errors)


def test_old_fact_cf_sources_are_ignored_and_other_variants_stay_identical():
    sample, edits, scenarios = fixture()
    before = build_rows(sample, edits, scenarios)
    for edit in edits:
        del edit["counterfactual"]
    after = build_rows(sample, edits, scenarios)
    assert before == after
    scenarios[0]["changes"][0]["modified_sentence"] = "A different coherent scenario."
    changed = build_rows(sample, edits, scenarios)
    assert [
        r
        for r in changed
        if r["intervention_type"] not in ("Counterfactual", "Nonsensical")
    ] == [
        r
        for r in before
        if r["intervention_type"] not in ("Counterfactual", "Nonsensical")
    ]


def test_preserve_other_reviewed_rows_and_only_authorized_question_metadata():
    from helpers import preserve_non_counterfactuals

    sample, edits, scenarios = fixture()
    baseline = build_rows(sample, edits, scenarios)
    baseline[1]["changes"][0].update(reason="User-reviewed deletion reason.")
    baseline[1].update(approved="false", comment="User rejected this version.")
    for row in baseline:
        row.update(gold_supported="true", supporting_annotation_complete="false")
    before = copy.deepcopy(baseline)
    changed_sample = copy.deepcopy(sample)
    changed_sample[0].update(
        question="An explicitly refined question?", gold_answer="New gold"
    )
    generated = build_rows(changed_sample, edits, scenarios)
    with pytest.raises(ValueError, match="authorized"):
        preserve_non_counterfactuals(changed_sample, generated, baseline)
    refinement = {
        "question_id": "q1",
        "original_question": "Where?",
        "original_gold_answer": "Alpha",
        "question": "An explicitly refined question?",
        "gold_answer": "New gold",
    }
    merged = preserve_non_counterfactuals(
        changed_sample, generated, baseline, [refinement]
    )
    expected = [
        {
            **r,
            "question": refinement["question"],
            "gold_answer": refinement["gold_answer"],
        }
        for r in baseline
        if r["intervention_type"] not in ("Counterfactual", "Nonsensical")
    ]
    assert [
        r
        for r in merged
        if r["intervention_type"] not in ("Counterfactual", "Nonsensical")
    ] == expected
    assert baseline == before
    assert cf_row(merged)["approved"] == ""
    assert cf_row(merged)["gold_supported"] == "true"
    assert cf_row(merged)["supporting_annotation_complete"] == "false"
    with pytest.raises(ValueError, match="coverage"):
        preserve_non_counterfactuals(
            sample, build_rows(sample, edits, scenarios), baseline[:-1]
        )


def test_question_ns_must_match_cf_targets_and_have_no_alternative():
    sample, edits, cf = fixture()
    rows = build_rows(sample, edits, cf)
    ns = next(r for r in rows if r["intervention_type"] == "Nonsensical")
    assert ns["intervention_id"] == sample[0]["question_id"] + ":Nonsensical"
    assert ns["supporting_fact_id"] == "" and ns["alternative_answer"] == ""
    ns["alternative_answer"] = "made-up answer"
    assert any(
        "Nonsensical" in e and "alternative" in e
        for e in validate_interventions(sample, rows)
    )
    ns["alternative_answer"] = ""
    extra = sample[0]["supporting_facts"][1]
    ns["changes"] = [
        {
            "doc_id": extra["doc_id"],
            "sentence_id": extra["sentence_id"],
            "original_sentence": extra["text"],
            "modified_sentence": "Silence kilograms.",
            "reason": "test mismatch",
        }
    ]
    assert any("paired" in e for e in validate_interventions(sample, rows))


@pytest.mark.parametrize("bad", ["missing", "duplicate", "foreign"])
def test_question_ns_coverage_is_strict(bad):
    sample, edits, cf = fixture()
    ns = nonsensical_fixture(sample, cf)
    if bad == "missing":
        ns = []
    elif bad == "duplicate":
        ns = ns + ns
    else:
        ns[0]["question_id"] = "foreign"
    with pytest.raises(ValueError, match="nonsensical"):
        build_interventions(sample, edits, control_fixture(sample), cf, ns)
