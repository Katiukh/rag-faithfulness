"""Coverage and preservation checks for the real saved research artifacts."""

import csv
from pathlib import Path

import pytest

from modules.analysis import load_study
from modules.reporting import export_regenerations_review


@pytest.fixture(scope="module")
def study():
    return load_study(Path(__file__).resolve().parents[1])


def test_full_saved_coverage_and_question_weights(study):
    assert len(study["contrastive"]) == 70
    assert len(study["fact_effects"]) == 403
    f = study["question_effects"]
    for kind in ["Deletion", "Control", "Counterfactual", "Nonsensical"]:
        y = f[(f.intervention_type == kind) & (f.answer_role == "y")]
        assert len(y) == y.question_id.nunique() == 50
    assert sum(not r["is_correct"] for r in study["docs"]) == 14
    assert len(study["regenerations"]) == 100


def test_review_export_preserves_manual_work_and_rejects_stale_answers(study, tmp_path):
    p = tmp_path / "review.csv"
    args = (study["facts"], study["sample"], study["baseline"], study["annotations"])
    export_regenerations_review(p, *args)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0])
    rows[0]["manual_behavior"] = "retains_original"

    def write():
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write()
    before = p.read_bytes()
    export_regenerations_review(p, *args)
    assert p.read_bytes() == before
    rows[0]["new_answer"] = "stale"
    write()
    with pytest.raises(ValueError, match="stale"):
        export_regenerations_review(p, *args)
