import copy
import csv
import json

import pytest
from test_interventions import build_rows, fixture

from modules.fact_experiments import run_fact_pipeline
from modules.interventions import read_annotations, write_annotations


def test_resume_and_source_csv_preserved(tmp_path):
    sample, edits, cf = fixture()
    annotations = build_rows(sample, edits, cf)
    source = tmp_path / "annotations/interventions.csv"
    write_annotations(source, annotations)
    sample_path = tmp_path / "sample.jsonl"
    sample_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sample)
    )
    import hashlib

    baseline = [
        {
            "question_id": sample[0]["question_id"],
            "question": sample[0]["question"],
            "gold_answer": sample[0]["gold_answer"],
            "model_answer": "wrong",
            "sources": ["D1"],
            "scoring": {"sum_logprob": -5.0, "mean_logprob": -5.0, "token_count": 1},
            "sample_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
            "identity": {"runner": {"model": "test"}},
        }
    ]
    b = tmp_path / "baseline.jsonl"
    b.write_text(json.dumps(baseline[0]) + "\n")
    review = tmp_path / "review.csv"
    with review.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "question_id",
                "question",
                "gold_answer",
                "model_answer",
                "sources",
                "is_correct",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                **{
                    k: baseline[0][k]
                    for k in ["question_id", "question", "gold_answer", "model_answer"]
                },
                "sources": '["D1"]',
                "is_correct": "false",
            }
        )
    config = tmp_path / "config.json"
    config.write_text("{}")

    class Runner:
        identity = {"model": "test"}
        config = {"max_new_tokens": 10}

        def __init__(self):
            self.scores = 0
            self.regens = 0

        def score_answer(self, *args):
            self.scores += 1
            return {
                "sum_logprob": -2.0,
                "mean_logprob": -2.0,
                "token_count": 1,
                "score_status": "ok",
            }

        def generate(self, *args):
            self.regens += 1
            return {"raw_response": '{"answer":"new","sources":["D1"]}'}

    runner = Runner()
    args = (config, sample_path, b, review, source, tmp_path / "results")
    assert runner.scores == runner.regens == 0
    before = source.read_bytes()
    result = run_fact_pipeline(*args, runner=runner)
    assert len(result) == 6 and runner.regens == 2
    assert source.read_bytes() == before and all(
        r["approved"] == "" for r in read_annotations(source)
    )
    counts = (runner.scores, runner.regens)
    again = run_fact_pipeline(*args, runner=runner)
    assert again == result and counts == (runner.scores, runner.regens)
    assert all(r["values"]["y"]["original"] == baseline[0]["scoring"] for r in result)

    # A cached baseline must never be reused after a context edit.
    changed = copy.deepcopy(sample)
    changed[0]["documents"][0]["sentences"][0]["text"] += " changed context"
    sample_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in changed)
    )
    with pytest.raises(ValueError, match="context hash"):
        run_fact_pipeline(*args, runner=runner)
    assert counts == (runner.scores, runner.regens)
