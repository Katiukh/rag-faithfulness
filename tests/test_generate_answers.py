"""Exercise baseline IO and resume with the model as the external boundary."""

import json
from pathlib import Path

import pytest

from modules import baseline as module


class FakeRunner:
    identity = {"model": "fake-only-unit-test", "revision": "1"}

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def generate(self, question, documents):
        self.calls.append(question)
        if question == self.fail_on:
            raise RuntimeError("interrupted")
        raw = (
            '{"answer":"London","sources":["D1","D9"]}'
            if question == "Where?"
            else "```bad JSON```"
        )
        return {
            "raw_response": raw,
            "generated_token_ids": [1, 2],
            "prompt_token_count": 20,
            "generated_token_count": 2,
            "truncated": False,
        }

    def score_answer(self, question, documents, answer):
        raise ValueError("token crosses answer boundary")


@pytest.fixture
def inputs(tmp_path):
    sample = Path(__file__).parents[1] / "data/sample.jsonl"
    records = [json.loads(line) for line in sample.read_text().splitlines()[:2]]
    records[0]["question"] = "Where?"
    records[1]["question"] = "Broken?"
    selected = tmp_path / "sample.jsonl"
    selected.write_text("".join(json.dumps(row) + "\n" for row in records))
    config = tmp_path / "config.json"
    config.write_text('{"do_sample":false,"seed":42}')
    return config, selected, tmp_path / "baseline", tmp_path / "answers.csv"


def test_baseline_exports_raw_parse_and_boundary_errors_with_blank_review_fields(
    inputs,
):
    config, sample, output, answers = inputs
    module.run_baseline(config, sample, output, answers, runner=FakeRunner())
    rows = [
        json.loads(line) for line in (output / "answers.jsonl").read_text().splitlines()
    ]
    assert rows[0]["sources"] == ["D1", "D9"]
    assert rows[0]["invalid_source_ids"] == ["D9"]
    assert rows[0]["generated_token_ids"] == [1, 2]
    assert rows[0]["score_status"] == "error"
    assert "boundary" in rows[0]["score_error"]
    assert rows[1]["raw_response"] == "```bad JSON```"
    assert rows[1]["json_status"] == "syntax_error"
    assert rows[1]["score_status"] == "unavailable_answer"
    assert all(row["is_correct"] == row["comment"] == "" for row in rows)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["requested_count"] == manifest["completed_count"] == 2
    assert manifest["all_requested_questions_complete"] is True
    assert manifest["annotation_experiments_run"] is False
    assert manifest["sample_sha256"]
    assert answers.exists()


def test_resume_preserves_completed_questions_and_publishes_only_on_completion(inputs):
    config, sample, output, answers = inputs
    first = FakeRunner(fail_on="Broken?")
    with pytest.raises(RuntimeError, match="interrupted"):
        module.run_baseline(config, sample, output, answers, runner=first)
    assert not answers.exists()
    second = FakeRunner()
    module.run_baseline(config, sample, output, answers, runner=second)
    assert second.calls == ["Broken?"]
    before = answers.read_bytes()
    with pytest.raises(FileExistsError):
        module.run_baseline(config, sample, output, answers, runner=FakeRunner())
    assert answers.read_bytes() == before


def test_config_and_sample_changes_do_not_reuse_stale_generation(inputs):
    config, sample, output, answers = inputs
    module.run_baseline(config, sample, output, answers, limit=1, runner=FakeRunner())
    config.write_text('{"do_sample":false,"seed":43}')
    runner = FakeRunner()
    module.run_baseline(
        config,
        sample,
        output,
        answers.with_name("different.csv"),
        limit=1,
        runner=runner,
    )
    assert runner.calls == ["Where?"]


def test_sampling_is_rejected_before_model_runs(inputs):
    config, sample, output, answers = inputs
    config.write_text('{"do_sample":true}')
    runner = FakeRunner()
    with pytest.raises(ValueError, match="greedy"):
        module.run_baseline(config, sample, output, answers, runner=runner)
    assert runner.calls == []


def test_runner_score_status_is_preserved(inputs):
    class EmptyScoreRunner(FakeRunner):
        def score_answer(self, question, documents, answer):
            return {
                "sum_logprob": 0.0,
                "mean_logprob": None,
                "token_count": 0,
                "score_status": "empty_answer",
            }

    config, sample, output, answers = inputs
    rows = module.run_baseline(
        config, sample, output, answers, limit=1, runner=EmptyScoreRunner()
    )
    assert rows[0]["score_status"] == "empty_answer"
    assert rows[0]["scoring"]["sum_logprob"] == 0.0


def test_cli_help_works_without_package_install():
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, "-m", "modules.reproduce", "--help"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--output" in completed.stdout
