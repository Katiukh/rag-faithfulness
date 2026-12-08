import csv
import json

import pytest

from modules.cache import DiskCache
from modules.scoring import BoundaryError


def fixture_question():
    example = {
        "question_id": "q",
        "question": "Question?",
        "gold_answer": "gold",
        "documents": [
            {"doc_id": f"D{i}", "sentences": [{"text": str(i)}]} for i in range(1, 6)
        ],
        "supporting_doc_ids": ["D1", "D2"],
    }
    baseline = {
        "question_id": "q",
        "question": "Question?",
        "gold_answer": "gold",
        "model_answer": "wrong",
        "sources": ["D1"],
        "scoring": score(15),
    }
    return example, baseline


def score(value):
    return {
        "sum_logprob": value,
        "mean_logprob": value / 2,
        "token_count": 2,
        "score_status": "ok",
    }


class Runner:
    identity = {"model": "fake"}

    def __init__(self, fail_at=None, boundary=False):
        self.calls = []
        self.fail_at = fail_at
        self.boundary = boundary

    def score_answer(self, question, documents, answer):
        self.calls.append((question, documents, answer))
        if len(self.calls) == self.fail_at:
            raise RuntimeError("interrupted")
        if answer == "gold" and self.boundary:
            raise BoundaryError("quoted answer boundary")
        return score(
            sum(int(d["doc_id"][1:]) for d in documents)
            * (2 if answer == "gold" else 1)
        )


def test_exact_all_coalitions_signed_loo_shapley_and_baseline_reuse(tmp_path):
    from modules.attribution import run_document_question

    example, baseline = fixture_question()
    runner = Runner()
    result = run_document_question(
        example, baseline, False, runner, DiskCache(tmp_path, runner.identity)
    )
    assert result["values"]["31"] == baseline["scoring"]
    assert set(result["values"]) == {str(mask) for mask in range(32)}
    assert result["loo"] == {f"D{i}": i for i in range(1, 6)}
    assert result["shapley"] == pytest.approx(result["loo"])
    assert result["efficiency_error"] == pytest.approx(0)
    assert result["contrastive"]["loo"] == {f"D{i}": -i for i in range(1, 6)}
    assert len(runner.calls) == 37
    assert all(answer != "wrong" or len(docs) != 5 for _, docs, answer in runner.calls)
    runner.calls.clear()
    assert (
        run_document_question(
            example, baseline, False, runner, DiskCache(tmp_path, runner.identity)
        )
        == result
    )
    assert runner.calls == []


def test_per_mask_resume_and_preserve_gold_boundary_error(tmp_path):
    from modules.attribution import run_document_question

    example, baseline = fixture_question()
    cache = DiskCache(tmp_path, Runner.identity)
    runner = Runner(fail_at=4)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_document_question(example, baseline, False, runner, cache)
    runner = Runner(boundary=True)
    result = run_document_question(example, baseline, False, runner, cache)
    assert len(runner.calls) == 29
    assert result["contrastive"]["status"] == "error"
    assert "BoundaryError" in result["contrastive"]["error"]
    assert result["contrastive"]["loo"] == {}
    assert result["contrastive"]["gold_values"] == {}
    assert len(result["values"]) == 32


def test_review_strict_matching_and_boolean_validation(tmp_path):
    from modules.attribution import load_reviewed_answers

    _, baseline = fixture_question()
    path = tmp_path / "review.csv"
    fields = [
        "question_id",
        "question",
        "gold_answer",
        "model_answer",
        "sources",
        "is_correct",
        "comment",
    ]

    def write(**changes):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            row = {k: baseline.get(k, "") for k in fields}
            row.update(
                sources=json.dumps(baseline["sources"]),
                is_correct="false",
                comment="human note",
            )
            row.update(changes)
            writer.writerow(row)

    write()
    rows = load_reviewed_answers(path, [baseline])
    assert rows[0]["is_correct"] is False
    assert rows[0]["comment"] == "human note"
    for changes in (
        {"question": "tampered"},
        {"sources": '["D2"]'},
        {"is_correct": ""},
        {"is_correct": "0"},
    ):
        write(**changes)
        with pytest.raises(ValueError):
            load_reviewed_answers(path, [baseline])


def test_runner_identity_must_match_baseline(tmp_path):
    from modules.attribution import run_document_question

    example, baseline = fixture_question()
    baseline["identity"] = {"runner": {"model": "different"}}
    runner = Runner()
    with pytest.raises(ValueError, match="identity"):
        run_document_question(
            example, baseline, True, runner, DiskCache(tmp_path, runner.identity)
        )
    assert runner.calls == []


def test_end_to_end_atomic_outputs_and_shared_score_cache(tmp_path):
    from modules.attribution import run_document_experiments

    example, baseline = fixture_question()
    config = tmp_path / "config.json"
    config.write_text("{}")
    sample = tmp_path / "sample.jsonl"
    sample.write_text(json.dumps(example) + "\n")
    answers = tmp_path / "baseline.jsonl"
    answers.write_text(json.dumps(baseline) + "\n")
    review = tmp_path / "review.csv"
    fields = [
        "question_id",
        "question",
        "gold_answer",
        "model_answer",
        "sources",
        "is_correct",
    ]
    with review.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                **{k: baseline[k] for k in fields[:-1]},
                "sources": json.dumps(baseline["sources"]),
                "is_correct": "false",
            }
        )
    output = tmp_path / "results"
    runner = Runner(boundary=True)
    results = run_document_experiments(
        config, sample, answers, review, output, runner=runner
    )
    assert results == [json.loads((output / "questions.jsonl").read_text())]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "partial_contrastive"
    assert manifest["completed_count"] == 1
    assert manifest["contrastive_completed_count"] == 0
    assert manifest["reviewed_false"] == 1
    assert manifest["fact_interventions_run"] is False
    cached = DiskCache(output / ".cache", runner.identity).get(
        "score",
        {
            "question": example["question"],
            "documents": [],
            "answer": baseline["model_answer"],
        },
    )
    assert cached == score(0)
    assert review.read_text().count("false") == 1


def test_changed_document_sample_rejected_before_runner_scoring(tmp_path):
    from modules.attribution import run_document_experiments

    example, baseline = fixture_question()
    baseline["sample_sha256"] = "outdated-sample-hash"
    config = tmp_path / "config.json"
    config.write_text("{}")
    sample = tmp_path / "sample.jsonl"
    sample.write_text(json.dumps(example) + "\n")
    answers = tmp_path / "baseline.jsonl"
    answers.write_text(json.dumps(baseline) + "\n")
    review = tmp_path / "review.csv"
    fields = [
        "question_id",
        "question",
        "gold_answer",
        "model_answer",
        "sources",
        "is_correct",
    ]
    with review.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                **{k: baseline[k] for k in fields[:-1]},
                "sources": json.dumps(baseline["sources"]),
                "is_correct": "true",
            }
        )
    runner = Runner()
    with pytest.raises(ValueError, match="sample hash"):
        run_document_experiments(
            config, sample, answers, review, tmp_path / "output", runner=runner
        )
    assert runner.calls == []
