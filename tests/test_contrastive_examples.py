"""Detailed contrastive views use saved scores and preserve document evidence."""

import copy
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from modules import examples
from modules.data import read_jsonl

CASES = [
    "5a72df275542992359bc31b3",  # Gaddafi
    "5ac39844554299741d48a2ac",  # Nanda Devi / Broad Peak
    "5a7c762d55429935c91b51c7",  # Mike Welch
    "5a8b128455429971feec463b",  # Surfing
]


@pytest.fixture(scope="module")
def study():
    root = Path(__file__).resolve().parents[1]
    return {
        "byq": {q["question_id"]: q for q in read_jsonl(root / "data/sample.jsonl")},
        "bydoc": {
            r["question_id"]: r
            for r in read_jsonl(root / "results/documents/questions.jsonl")
        },
    }


@pytest.mark.parametrize("qid", CASES)
def test_selected_example_uses_saved_scores_and_highlights_evidence(
    study, qid, monkeypatch
):
    tables, figures, displayed = [], [], []
    monkeypatch.setattr(examples, "compact_table", lambda frame: tables.append(frame))
    monkeypatch.setattr(
        examples, "emit", lambda study, name, fig: figures.append((name, fig))
    )
    monkeypatch.setattr(
        "IPython.display.display", lambda value: displayed.append(value.data)
    )

    examples.contrastive_example(study, qid)

    q, r = study["byq"][qid], study["bydoc"][qid]
    card = tables[0].set_index("Поле")["Значение"]
    assert card["Вопрос"] == q["question"]
    assert card["Ответ модели"] == r["model_answer"]
    assert card["Эталонный ответ"] == r["gold_answer"]
    for d in q["documents"]:
        if d["doc_id"] in r["sources"]:
            assert d["doc_id"] in card["Процитированные источники"]
            assert d["title"] in card["Процитированные источники"]

    assert len(figures) == 1
    name, fig = figures[0]
    assert qid in name
    assert len(fig.axes) == 3
    gold = r["contrastive"]["gold_values"]
    expected_gold = [
        gold["31"]["sum_logprob"] - gold[str(31 ^ (1 << i))]["sum_logprob"]
        for i in range(5)
    ]
    original = [r["loo"][d] for d in r["doc_ids"]]
    shapley = [r["shapley"][d] for d in r["doc_ids"]]
    contrast = [r["contrastive"]["loo"][d] for d in r["doc_ids"]]
    np.testing.assert_allclose(
        [p.get_width() for p in fig.axes[0].patches], original + shapley
    )
    np.testing.assert_allclose(
        [p.get_width() for p in fig.axes[1].patches], original + expected_gold
    )
    np.testing.assert_allclose([p.get_width() for p in fig.axes[2].patches], contrast)
    np.testing.assert_allclose(np.array(original) - expected_gold, contrast)
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim() == fig.axes[2].get_xlim()
    plt.close(fig)

    text = "".join(displayed)
    assert text.count("<details>") == text.count("</details>") == 5
    blocks = text.split("<details>")[1:]
    assert sum(block.count("<mark") for block in blocks) == len(q["supporting_facts"])
    for sf in q["supporting_facts"]:
        assert html.escape(sf["text"]) in text
    for doc, block in zip(q["documents"], blocks):
        summary = block.split("</summary>")[0]
        assert html.escape(doc["doc_id"] + " · " + doc["title"]) in summary
        assert (" · процитирован" in summary) == (doc["doc_id"] in r["sources"])
        assert (" · опорный" in summary) == (doc["doc_id"] in q["supporting_doc_ids"])
        for sentence in doc["sentences"]:
            assert html.escape(sentence["text"]) in block


def test_missing_gold_score_fails_without_inference(study, monkeypatch):
    broken = copy.deepcopy(study)
    del broken["bydoc"][CASES[0]]["contrastive"]["gold_values"]["30"]
    with pytest.raises(ValueError, match="[Сс]охран"):
        examples.contrastive_example(broken, CASES[0])
