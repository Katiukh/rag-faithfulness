import csv
import json

import pytest

from modules.answers import answer_metrics, parse_response, write_answers_csv


def test_parse_keeps_citations_and_reports_invalid_and_duplicate_ids():
    parsed = parse_response('{"answer":"Да","sources":["D2","D9","D2"]}', ["D1", "D2"])
    assert parsed == {
        "model_answer": "Да",
        "sources": ["D2", "D9", "D2"],
        "json_status": "ok",
        "invalid_source_ids": ["D9"],
        "duplicate_source_ids": ["D2"],
        "parse_error": None,
    }


@pytest.mark.parametrize(
    "raw",
    [
        '```json\n{"answer":"a","sources":[]}\n```',
        'prefix {"answer":"a","sources":[]}',
        '{"answer":"a","sources":[]} trailing',
        '{"answer":"a","answer":"b","sources":[]}',
        '{"answer":"a","sources":[],"x":NaN}',
    ],
)
def test_parse_rejects_non_strict_json_without_repairs(raw):
    result = parse_response(raw, ["D1"])
    assert result["json_status"] == "syntax_error"
    assert result["model_answer"] is None
    assert result["sources"] == []
    assert result["parse_error"]


@pytest.mark.parametrize(
    "raw,answer,sources",
    [
        ("[]", None, []),
        ('{"answer":3,"sources":["D1"]}', None, ["D1"]),
        ('{"answer":"a","sources":"D1"}', "a", []),
        ('{"answer":"a","sources":["D1",2]}', "a", ["D1", 2]),
        ('{"answer":"a"}', "a", []),
    ],
)
def test_parse_reports_schema_errors_and_preserves_available_fields(
    raw, answer, sources
):
    result = parse_response(raw, ["D1"])
    assert result["json_status"] == "schema_error"
    assert result["model_answer"] == answer
    assert result["sources"] == sources
    assert result["parse_error"]


@pytest.mark.parametrize(
    "prediction,gold,em,f1",
    [
        ("The U.S.A.!", "usa", 1, 1),
        ("red red blue", "red blue blue", 0, 2 / 3),
        ("yes", "yes indeed", 0, 0),
        ("noanswer", "noanswer", 1, 1),
        ("", "", 1, 0),
        (None, "anything", 0, 0),
    ],
)
def test_official_hotpot_answer_metrics(prediction, gold, em, f1):
    result = answer_metrics(prediction, gold)
    assert result["exact_match"] == em
    assert result["f1"] == pytest.approx(f1)


def test_csv_round_trips_unicode_json_lists_and_keeps_manual_columns_blank(tmp_path):
    path = tmp_path / "answers.csv"
    write_answers_csv(
        path,
        [
            {
                "question_id": "q1",
                "question": 'Где, "он"?',
                "gold_answer": "Якутск",
                "model_answer": "Якутск",
                "sources": ["D1"],
                "exact_match": 1.0,
                "f1": 1.0,
                "raw_response": "{\nraw\n}",
                "json_status": "ok",
                "invalid_source_ids": [],
            }
        ],
    )
    assert path.read_bytes().startswith(b'\xef\xbb\xbf"question_id"')
    with path.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["question"] == 'Где, "он"?'
    assert json.loads(row["sources"]) == ["D1"]
    assert json.loads(row["invalid_source_ids"]) == []
    assert row["is_correct"] == row["comment"] == ""
    assert row["raw_response"] == "{\nraw\n}"
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_answers_csv(path, [])
    assert path.read_bytes() == before


def test_failed_csv_export_does_not_publish_partial_manual_table(tmp_path):
    path = tmp_path / "answers.csv"

    def interrupted():
        yield {"question_id": "q1", "model_answer": "valid first row"}
        raise RuntimeError("interrupted between model records")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_answers_csv(path, interrupted())
    assert not path.exists()
    write_answers_csv(path, [{"question_id": "q1"}])
    assert path.exists()
