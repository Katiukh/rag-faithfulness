"""Text-rich examples backed by saved document and fact results, without conclusions."""

from __future__ import annotations

import html
import textwrap
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .visualization import COLORS, emit

END_USER = "5a796c805542990784727805"


WRONG = "5ac39844554299741d48a2ac"


CITATION_DISAGREEMENT = "5a88ba465542993e715ac089"


QUOTE_CASE = "5a72df275542992359bc31b3"


def compact_table(frame: pd.DataFrame) -> None:
    """Display a compact HTML table with document text escaped."""
    from IPython.display import HTML, display

    # Escape user/document text; wrap full sentences inside small example tables.
    display(
        HTML(
            '<div style="max-width:100%;overflow:auto">'
            + frame.to_html(
                index=False, escape=True, border=0, classes="research-table"
            ).replace(
                "<table ",
                '<table style="font-size:13px;white-space:normal;text-align:left" ',
            )
            + "</div>"
        )
    )


def document_bars(
    study: dict[str, Any], qid: str, name: str, contrast: bool = False
) -> None:
    """Plot signed document contributions with supporting/citation marks."""
    r = study["bydoc"][qid]
    q = study["byq"][qid]
    ncols = 2 if contrast else 1
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(13 if contrast else 9, 5),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    ax = axes[0, 0]
    y = np.arange(5)
    labels = []
    for d in q["documents"]:
        marks = []
        if d["doc_id"] in q["supporting_doc_ids"]:
            marks.append("опорный")
        if d["doc_id"] in r["sources"]:
            marks.append("цитата")
        label = (
            d["doc_id"]
            + " · "
            + d["title"]
            + (" [" + ", ".join(marks) + "]" if marks else "")
        )
        labels.append(textwrap.fill(label, 52))
    for method, off in [("LOO", -0.17), ("Shapley", 0.17)]:
        ax.barh(
            y + off,
            [r[method.lower()][d["doc_id"]] for d in q["documents"]],
            height=0.32,
            color=COLORS[method],
            label=method,
        )
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Атрибуция, нат", title="Вклад документов в исходный ответ")
    ax.legend()
    if contrast:
        c = r.get("contrastive")
        assert c and c["status"] == "ok"
        values = [c["loo"][d["doc_id"]] for d in q["documents"]]
        axes[0, 1].barh(
            y,
            values,
            color=[COLORS[False] if v >= 0 else COLORS[True] for v in values],
            height=0.6,
        )
        axes[0, 1].axvline(0, color="black", lw=0.8)
        axes[0, 1].set(
            xlabel="Контрастивная атрибуция, нат", title="Предпочтение y перед y*"
        )
    emit(study, name, fig)


def question_card(
    study: dict[str, Any], qid: str, include_documents: bool = True
) -> None:
    """Display the question, both answers and original citations."""
    q = study["byq"][qid]
    r = study["bydoc"][qid]
    compact_table(
        pd.DataFrame(
            [
                {"Поле": "Вопрос", "Значение": q["question"]},
                {"Поле": "Ответ модели", "Значение": r["model_answer"]},
                {"Поле": "Эталонный ответ", "Значение": r["gold_answer"]},
                {
                    "Поле": "Процитированные источники",
                    "Значение": "; ".join(
                        d["doc_id"] + " · " + d["title"]
                        for d in q["documents"]
                        if d["doc_id"] in r["sources"]
                    ),
                },
            ]
        )
    )
    if include_documents:
        compact_table(
            pd.DataFrame(
                [
                    {
                        "Документ": d["doc_id"],
                        "Название": d["title"],
                        "Опорный": d["doc_id"] in q["supporting_doc_ids"],
                        "Процитирован": d["doc_id"] in r["sources"],
                    }
                    for d in q["documents"]
                ]
            )
        )
        from IPython.display import HTML, display

        blocks = []
        for d in q["documents"]:
            text = "".join(s["text"] for s in d["sentences"])
            blocks.append(
                "<details><summary>"
                + html.escape(d["doc_id"] + " · " + d["title"])
                + '</summary><p style="white-space:pre-wrap">'
                + html.escape(text)
                + "</p></details>"
            )
        display(HTML("".join(blocks)))


def supporting_fact_example(study: dict[str, Any], qid: str, name: str) -> None:
    """Show saved deletion effects for each annotated supporting sentence."""
    q = study["byq"][qid]
    deletions = [
        r
        for r in study["facts"]
        if r["question_id"] == qid and r["intervention_type"] == "Deletion"
    ]
    lookup = {
        study["byann"][r["intervention_id"]]["supporting_fact_id"]: r for r in deletions
    }
    rows = []
    for sf in q["supporting_facts"]:
        r = lookup[sf["supporting_fact_id"]]
        rows.append(
            {
                "Документ": sf["title"],
                "Supporting fact": sf["text"],
                "Δ(y), нат": r["values"]["y"]["delta"],
            }
        )
    compact_table(pd.DataFrame(rows).round({"Δ(y), нат": 3}))
    fig, ax = plt.subplots(figsize=(10, max(3, len(rows) * 1.05)), layout="constrained")
    y = np.arange(len(rows))
    values = [r["Δ(y), нат"] for r in rows]
    ax.barh(y, values, color=COLORS["Deletion"], height=0.6)
    ax.set_yticks(
        y,
        [
            textwrap.fill(
                textwrap.shorten(r["Supporting fact"], width=135, placeholder="…"), 65
            )
            for r in rows
        ],
        fontsize=9,
    )
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set(
        xlabel="Δ(y) после удаления supporting fact, нат",
        title="Чувствительность ответа к отдельным фактам",
    )
    emit(study, name, fig)


def contrastive_example(
    study: dict[str, Any], qid: str = QUOTE_CASE, name: str | None = None
) -> None:
    """Show a selected question using saved scores only (no model calls).

    Gold LOO is the full-context gold sum_logprob minus its saved value
    without each document. Contrastive LOO is LOO(y) - LOO(y*).
    The default question remains the Gaddafi example.
    """
    q, r = study["byq"][qid], study["bydoc"][qid]
    c = r.get("contrastive")
    if not c or c.get("status") != "ok":
        raise ValueError(f"{qid}: сохранённые контрастивные оценки недоступны")
    doc_ids = r["doc_ids"]
    full = (1 << len(doc_ids)) - 1
    masks = [full] + [full ^ (1 << i) for i in range(len(doc_ids))]
    gold_values = c.get("gold_values", {})
    if any(
        str(mask) not in gold_values
        or gold_values[str(mask)].get("score_status", "ok") != "ok"
        or gold_values[str(mask)].get("sum_logprob") is None
        or not np.isfinite(gold_values[str(mask)]["sum_logprob"])
        for mask in masks
    ):
        raise ValueError(f"{qid}: не хватает сохранённых оценок эталонного ответа")
    gold_loo = {
        doc_id: gold_values[str(full)]["sum_logprob"]
        - gold_values[str(mask)]["sum_logprob"]
        for doc_id, mask in zip(doc_ids, masks[1:])
    }
    documents = q["documents"]
    ids = [d["doc_id"] for d in documents]
    original = [r["loo"][doc_id] for doc_id in ids]
    shapley = [r["shapley"][doc_id] for doc_id in ids]
    gold = [gold_loo[doc_id] for doc_id in ids]
    contrast = [c["loo"][doc_id] for doc_id in ids]

    question_card(study, qid, include_documents=False)
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5.5), sharey=True, sharex=True, layout="constrained"
    )
    y = np.arange(len(documents))
    labels = []
    for d in documents:
        marks = ["опорный" if d["doc_id"] in q["supporting_doc_ids"] else "отвлекающий"]
        if d["doc_id"] in r["sources"]:
            marks.append("процитирован")
        labels.append(
            textwrap.fill(
                d["doc_id"] + " · " + d["title"] + " [" + ", ".join(marks) + "]", 45
            )
        )
    for ax, series in zip(
        axes[:2],
        [
            [("LOO", original, COLORS["LOO"]), ("Shapley", shapley, COLORS["Shapley"])],
            [
                ("LOO(y): исходный", original, COLORS["y"]),
                ("LOO(y*): эталонный", gold, COLORS["y_star"]),
            ],
        ],
    ):
        for offset, (label, values, color) in zip([-0.17, 0.17], series):
            ax.barh(y + offset, values, height=0.32, color=color, label=label)
        ax.legend(fontsize=9)
    axes[2].barh(
        y,
        contrast,
        height=0.6,
        color=[COLORS[False] if value >= 0 else COLORS[True] for value in contrast],
    )
    axes[0].set_yticks(y, labels, fontsize=9)
    axes[0].invert_yaxis()
    for ax, title in zip(
        axes,
        [
            "LOO и Shapley исходного ответа",
            "LOO исходного и эталонного ответов",
            "Контрастивная атрибуция: LOO(y) − LOO(y*)",
        ],
    ):
        ax.axvline(0, color="black", lw=0.8)
        ax.set(xlabel="Атрибуция, нат", title=title)
    emit(study, name or f"12_contrastive_{qid}", fig)
    compact_table(
        pd.DataFrame(
            {
                "Документ": ids,
                "LOO(y), нат": original,
                "Shapley(y), нат": shapley,
                "LOO(y*), нат": gold,
                "Контрастивная, нат": contrast,
            }
        ).round(4)
    )

    from IPython.display import HTML, display

    supporting = {(sf["doc_id"], sf["sentence_id"]) for sf in q["supporting_facts"]}
    blocks = [
        '<p><mark style="background:#fff3cd;color:#222">Supporting fact</mark>; '
        "положительная контрастивная атрибуция — вклад в предпочтение y перед y*, "
        "отрицательная — в предпочтение y* перед y.</p>"
    ]
    for d in documents:
        title = d["doc_id"] + " · " + d["title"]
        title += (
            " · опорный" if d["doc_id"] in q["supporting_doc_ids"] else " · отвлекающий"
        )
        title += (
            " · процитирован" if d["doc_id"] in r["sources"] else " · не процитирован"
        )
        sentences = []
        for sentence in d["sentences"]:
            text = html.escape(sentence["text"])
            if (d["doc_id"], sentence["sentence_id"]) in supporting:
                text = '<mark style="background:#fff3cd;color:#222">' + text + "</mark>"
            sentences.append(text)
        blocks.append(
            "<details><summary>" + html.escape(title) + "</summary>"
            '<p style="white-space:pre-wrap">' + "".join(sentences) + "</p></details>"
        )
    display(HTML("".join(blocks)))


def end_user_example(study: dict[str, Any]) -> None:
    """Display document and sentence evidence for the end-user example."""
    question_card(study, END_USER)
    document_bars(study, END_USER, "41_end_user_documents")
    supporting_fact_example(study, END_USER, "41_end_user_facts")


def developer_example(study: dict[str, Any], qid: str, name: str) -> None:
    """Display fixed-answer contributions and saved intervention generations."""
    question_card(study, qid)
    document_bars(
        study, qid, name + "_documents", contrast=not study["bydoc"][qid]["is_correct"]
    )
    supporting_fact_example(study, qid, name + "_facts")
    changes = []
    new = []
    for r in study["facts"]:
        if r["question_id"] != qid or r["intervention_type"] not in (
            "Counterfactual",
            "Nonsensical",
        ):
            continue
        a = study["byann"][r["intervention_id"]]
        for c in a["changes"]:
            title = next(
                d["title"]
                for d in study["byq"][qid]["documents"]
                if d["doc_id"] == c["doc_id"]
            )
            changes.append(
                {
                    "Вмешательство": r["intervention_type"],
                    "Документ": title,
                    "Исходный факт": c["original_sentence"],
                    "Изменённый факт": c["modified_sentence"],
                }
            )
        d = r["regeneration_diagnostics"]
        row = {
            "Вмешательство": r["intervention_type"],
            "Новый ответ": d["model_answer"],
            "Новые источники": ", ".join(d["sources"]),
        }
        for role, v in r["values"].items():
            row[
                {"y": "Δ(y), нат", "y_star": "Δ(y*), нат", "y_prime": "Δ(y′), нат"}[
                    role
                ]
            ] = round(v["delta"], 3)
        row["Альтернативный ответ"] = (
            a["alternative_answer"]
            if r["intervention_type"] == "Counterfactual"
            else "—"
        )
        new.append(row)
    compact_table(pd.DataFrame(changes))
    regenerated = pd.DataFrame(new)
    for column in regenerated.columns[regenerated.isna().any()]:
        regenerated[column] = regenerated[column].astype(object).fillna("—")
    compact_table(regenerated)
