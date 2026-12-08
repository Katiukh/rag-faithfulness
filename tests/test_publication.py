"""Publication entry points must work without loading an inference engine."""

import csv
import importlib
import json
from pathlib import Path

import pytest


def test_analysis_is_read_only_without_model():
    from modules.analysis import load_study, prepare_notebook_study

    root = Path(__file__).resolve().parents[1]
    before = {p: p.read_bytes() for p in (root / "results").rglob("*") if p.is_file()}
    study = load_study(root)
    robust, tables = prepare_notebook_study(root)
    assert len(study["contrastive"]) == 70
    assert len(tables["max_sensitivity"]) == 300
    assert len(robust["robustness_contexts"]) == 450
    assert {
        p: p.read_bytes() for p in (root / "results").rglob("*") if p.is_file()
    } == before


def test_all_public_modules_import():
    for path in (Path(__file__).resolve().parents[1] / "modules").glob("*.py"):
        importlib.import_module("modules." + path.stem)


def test_analysis_paths_are_relative_to_supplied_project_root(tmp_path, monkeypatch):
    import shutil

    from modules.analysis import load_study, prepare_notebook_study

    original = Path(__file__).resolve().parents[1]
    root = tmp_path / "project"
    for folder in ("data", "results"):
        shutil.copytree(
            original / folder,
            root / folder,
            ignore=shutil.ignore_patterns(".cache", "records", "reproduced"),
        )
    monkeypatch.chdir(tmp_path)
    study = load_study(
        root, results_dir="results", review_path="data/answers_reviewed.csv"
    )
    robust, _ = prepare_notebook_study(
        root, results_dir="results", review_path="data/answers_reviewed.csv"
    )
    assert len(study["sample"]) == 50
    assert len(robust["robustness_contexts"]) == 450


def test_analysis_uses_supplied_review_counts(tmp_path, monkeypatch):
    import hashlib
    import shutil

    from modules.analysis import load_study
    from modules.data import read_jsonl, write_json

    original = Path(__file__).resolve().parents[1]
    for folder in ("data", "results"):
        shutil.copytree(
            original / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns(".cache", "records", "reproduced"),
        )
    review_path = tmp_path / "data/answers_reviewed.csv"
    with review_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    changed = next(row for row in rows if row["is_correct"].lower() == "false")
    changed["is_correct"] = "true"
    question_id = changed["question_id"]
    with review_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(review_path.read_bytes()).hexdigest()
    removed_targets = 0
    for scope, name in [
        ("documents", "questions.jsonl"),
        ("facts", "interventions.jsonl"),
    ]:
        path = tmp_path / "results" / scope / name
        records = read_jsonl(path)
        for record in records:
            if record["question_id"] != question_id:
                continue
            record["is_correct"] = True
            if scope == "documents":
                record.pop("contrastive")
            else:
                del record["values"]["y_star"]
                removed_targets += 1
        write_json(path, records, jsonl=True)
        manifest_path = path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if scope == "documents":
            manifest["review_sha256"] = digest
            manifest["contrastive_completed_count"] = 13
        else:
            manifest["identity"]["inputs"]["review"] = digest
        write_json(manifest_path, manifest)
    study = load_study(tmp_path)
    assert len(study["contrastive"]) == 65
    assert len(study["fact_effects"]) == 403 - removed_targets
    import matplotlib.pyplot as plt

    from modules import examples

    monkeypatch.setattr(examples, "emit", lambda study, name, fig: plt.close(fig))
    monkeypatch.setattr(examples, "compact_table", lambda frame: None)
    monkeypatch.setattr("IPython.display.display", lambda value: None)
    examples.developer_example(study, question_id, "correct_in_new_run")
    notebook = json.loads((original / "notebooks/experiments.ipynb").read_text())
    cell = next(
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and question_id in "".join(cell["source"])
    )

    def reject_contrast(*args, **kwargs):
        raise AssertionError("Correct examples have no contrastive scores")

    exec(
        "".join(cell["source"]),
        {
            "study": study,
            "question_card": examples.question_card,
            "contrastive_example": reject_contrast,
        },
    )


def test_full_reproduction_and_resume_use_frozen_inputs(tmp_path):
    from test_interventions import build_rows, fixture

    from modules.data import read_jsonl, write_json
    from modules.interventions import write_annotations
    from modules.reproduce import reproduce

    sample, edits, scenarios = fixture()
    write_json(tmp_path / "data/sample.jsonl", sample, jsonl=True)
    write_json(tmp_path / "data/model_config.json", {"model": "unit-test"})
    annotations = build_rows(sample, edits, scenarios)
    write_annotations(tmp_path / "data/annotations/interventions.csv", annotations)
    fact = sample[0]["supporting_facts"][0]
    write_json(
        tmp_path / "data/robustness/paraphrases.jsonl",
        [
            {
                "question_id": sample[0]["question_id"],
                "doc_id": fact["doc_id"],
                "sentence_id": fact["sentence_id"],
                "original_sentence": fact["text"],
                "modified_sentence": "An equivalent supporting fact.",
            }
        ],
        jsonl=True,
    )
    review = {key: sample[0][key] for key in ("question_id", "question", "gold_answer")}
    review.update(model_answer="Alpha", sources='["D1"]', is_correct="true")
    with (tmp_path / "data/answers_reviewed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review))
        writer.writeheader()
        writer.writerow(review)

    class Runner:
        identity = {"model": "unit-test"}
        config = {}
        calls = 0
        generations = 0

        def generate(self, question, documents):
            self.generations += 1
            return {"raw_response": '{"answer":"Alpha","sources":["D1"]}'}

        def score_answer(self, question, documents, answer):
            self.calls += 1
            value = -float(len(documents))
            return {
                "sum_logprob": value,
                "mean_logprob": value,
                "token_count": 1,
                "score_status": "ok",
                "token_ids": [1],
            }

    published = tmp_path / "results/documents/questions.jsonl"
    write_json(published, {"keep": "published"}, jsonl=True)
    before = published.read_bytes()
    runner = Runner()
    reproduce(tmp_path, runner=runner)
    output = tmp_path / "results/reproduced"
    assert len(read_jsonl(output / "documents/questions.jsonl")) == 1
    assert len(read_jsonl(output / "facts/interventions.jsonl")) == 6
    assert len(read_jsonl(output / "robustness/contexts.jsonl")) == 9
    assert runner.generations == 3  # baseline + CF + NS; robustness never generates
    counts = runner.calls, runner.generations
    reproduce(tmp_path, runner=runner)
    assert counts == (runner.calls, runner.generations)
    assert published.read_bytes() == before
    # A changed configuration must not bypass baseline resume validation.
    write_json(tmp_path / "data/model_config.json", {"model": "changed"})
    with pytest.raises(ValueError, match="configuration changed"):
        reproduce(tmp_path, runner=runner)


@pytest.mark.parametrize(
    "destination", [".", "results", "results/documents", "results/facts/nested"]
)
def test_reproduction_rejects_published_destinations_before_model_load(
    tmp_path, destination
):
    from modules.reproduce import reproduce

    with pytest.raises(ValueError):
        reproduce(tmp_path, output=destination)


def test_alternate_run_does_not_reuse_published_regeneration_labels(tmp_path):
    import shutil

    from modules.analysis import load_study

    root = Path(__file__).resolve().parents[1]
    results = tmp_path / "results"
    shutil.copytree(
        root / "results",
        results,
        ignore=shutil.ignore_patterns(".cache", "records", "reproduced"),
    )
    original = load_study(root)
    alternate = load_study(root, results_dir=results)
    assert (
        original["regeneration_review_path"] == root / "data/regenerations_review.csv"
    )
    assert alternate["regeneration_review_path"] == results / "regenerations_review.csv"
