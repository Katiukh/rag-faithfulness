"""Saved-results-only figures for the separate robustness notebook."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import GROUPS, subset
from .visualization import COLORS, boxes, correctness_legend, emit, reference_scatter


def sensitivity_plots(
    study: dict[str, Any], tables: dict[str, pd.DataFrame], scope: str
) -> None:
    df = tables["max_sensitivity"]
    df = df[df.scope == scope]
    title = {
        "permutation": "Перестановки документов",
        "paraphrase": "Локальное перефразирование",
        "combined": "Перестановки и локальное перефразирование",
    }[scope]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, (_, label, correct) in zip(axes, GROUPS):
        f = subset(df, correct)
        boxes(
            ax,
            [
                (method, f[f.method == method].max_sensitivity_nats, COLORS[method])
                for method in ["LOO", "Shapley"]
            ],
            ylabel="Max-sensitivity (L2), нат",
        )
        ax.set_title(label)
    fig.suptitle(title + ": максимум на проверенном наборе")
    emit(study, "51_" + scope + "_sensitivity", fig)


def position_detail(study: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    df = tables["context_effects"]
    df = df[df.variant_type == "permutation"]
    order = ["rotate_1", "rotate_2", "rotate_3", "rotate_4", "reverse"]
    labels = ["Сдвиг 1", "Сдвиг 2", "Сдвиг 3", "Сдвиг 4", "Обратный порядок"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, method in zip(axes, ["LOO", "Shapley"]):
        f = df[df.method == method]
        boxes(
            ax,
            [
                (label, f[f.variant_id == variant].l2_nats, COLORS[method])
                for label, variant in zip(labels, order)
            ],
            ylabel="L2 к исходным атрибуциям, нат",
        )
        ax.set_title(method)
        ax.tick_params(axis="x", labelrotation=25, labelsize=9)
    emit(study, "51_permutation_variants", fig)


def normalized_sensitivity(
    study: dict[str, Any], tables: dict[str, pd.DataFrame]
) -> None:
    df = tables["max_sensitivity"]
    df = df[df.scope == "combined"]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    boxes(
        ax,
        [
            (
                m + "\n" + label,
                subset(df[df.method == m], c).max_sensitivity_nats_per_token,
                COLORS[m],
            )
            for m in ["LOO", "Shapley"]
            for c, label in [(True, "Верные"), (False, "Неверные")]
        ],
        ylabel="Max-sensitivity (L2), нат/токен",
    )
    ax.set_title("Проверка влияния длины фиксированного ответа")
    emit(study, "53_sensitivity_per_token", fig)


def duplication_plots(study: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    df = tables["duplication"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, method in zip(axes, ["LOO", "Shapley"]):
        f = df[df.method == method]
        boxes(
            ax,
            [
                (label, f[key], COLORS[method])
                for key, label in [
                    ("original_source_attribution", "До копирования"),
                    ("source_attribution", "Оригинал"),
                    ("copy_attribution", "Копия"),
                    ("combined_attribution", "Оригинал + копия"),
                ]
            ],
            ylabel="Атрибуция, нат",
        )
        ax.set_title(method)
        ax.tick_params(axis="x", labelrotation=22, labelsize=9)
    emit(study, "54_duplicate_allocations", fig)
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.3), sharex=True, sharey=True, layout="constrained"
    )
    for ax, method in zip(axes, ["LOO", "Shapley"]):
        f = df[df.method == method]
        reference_scatter(
            ax,
            f.original_source_attribution.to_numpy(),
            f.combined_attribution.to_numpy(),
            "Исходный вклад опорного документа, нат",
            "Суммарный вклад оригинала и копии, нат",
            [COLORS[c] for c in f.is_correct],
        )
        ax.set_title(method)
        correctness_legend(ax)
    emit(study, "54_duplicate_paired", fig)


def misinformation_plots(
    study: dict[str, Any], tables: dict[str, pd.DataFrame]
) -> None:
    df = tables["context_effects"]
    df = df[df.variant_type.isin(["Counterfactual", "Nonsensical"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, method in zip(axes, ["LOO", "Shapley"]):
        f = df[df.method == method]
        boxes(
            ax,
            [
                (
                    kind + "\n" + label,
                    subset(f[f.variant_type == kind], c).l2_nats,
                    COLORS[kind],
                )
                for kind in ["Counterfactual", "Nonsensical"]
                for c, label in [(True, "Верные"), (False, "Неверные")]
            ],
            ylabel="L2 к исходным атрибуциям, нат",
        )
        ax.set_title(method)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Атрибуции фиксированного y после существующих CF/NS")
    emit(study, "55_cf_ns_attribution_changes", fig)
    # Existing answer and citation changes, without another generation.
    # Keep only the targeted saved-generation plot; no duplicate first-stage figures.
    gen = study["regenerations"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, key, title in zip(
        axes,
        ["answer_changed", "citations_changed"],
        ["Ответ изменён: 1 − EM к исходному", "Изменился набор цитат"],
    ):
        for i, kind in enumerate(["Counterfactual", "Nonsensical"]):
            f = gen[gen.intervention_type == kind]
            vals = [subset(f, c)[key].dropna().mean() for _, label, c in GROUPS]
            ax.bar(
                np.arange(3) + (i - 0.5) * 0.32,
                vals,
                0.32,
                color=COLORS[kind],
                label=kind,
            )
        ax.set(
            xticks=range(3),
            xticklabels=[g[1] for g in GROUPS],
            ylim=(0, 1.1),
            ylabel="Доля вопросов",
            title=title,
        )
        ax.legend(fontsize=8)
    emit(study, "55_reused_regeneration_metrics", fig)


def robustness_example(study: dict[str, Any], tables: dict[str, pd.DataFrame]) -> None:
    import pandas as pd

    from .examples import compact_table

    contexts = study["robustness_contexts"]
    mx = tables["max_sensitivity"]
    row = (
        mx[(mx.method == "Shapley") & (mx.scope == "combined")]
        .sort_values("max_sensitivity_nats", ascending=False)
        .iloc[0]
    )
    qid = row.question_id
    q = study["byq"][qid]
    b = study["bydoc"][qid]
    result = next(
        r
        for r in contexts
        if r["question_id"] == qid and r["variant_id"] == row.max_variant_id
    )
    compact_table(
        pd.DataFrame(
            [
                {"Поле": "Вопрос", "Значение": q["question"]},
                {"Поле": "Фиксированный ответ модели", "Значение": b["model_answer"]},
                {"Поле": "Эталонный ответ", "Значение": q["gold_answer"]},
                {
                    "Поле": "Изменение контекста",
                    "Значение": (
                        "Локальная перефразировка"
                        if result["variant_type"] == "paraphrase"
                        else "Обратный порядок"
                        if result["variant_id"] == "reverse"
                        else "Циклический сдвиг: " + result["variant_id"].split("_")[-1]
                    ),
                },
            ]
        )
    )
    if result["variant_type"] == "paraphrase":
        compact_table(
            pd.DataFrame(
                [
                    {
                        "Исходное предложение": result["change"]["original_sentence"],
                        "Перефразировка": result["change"]["modified_sentence"],
                    }
                ]
            )
        )
    else:
        names = {d["doc_id"]: d["title"] for d in q["documents"]}
        compact_table(
            pd.DataFrame(
                [
                    {"Позиция": i + 1, "До": names[before], "После": names[after]}
                    for i, (before, after) in enumerate(
                        zip(b["doc_ids"], result["doc_ids"])
                    )
                ]
            )
        )
    import textwrap

    y = np.arange(5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    titles = {d["doc_id"]: d["title"] for d in q["documents"]}
    for ax, m in zip(axes, ["LOO", "Shapley"]):
        ax.barh(
            y - 0.17,
            [b[m.lower()][d] for d in b["doc_ids"]],
            height=0.32,
            color=COLORS[m],
            label="Исходный контекст",
        )
        ax.barh(
            y + 0.17,
            [result[m.lower()][d] for d in b["doc_ids"]],
            height=0.32,
            color=COLORS[m],
            alpha=0.4,
            label="Изменённый контекст",
        )
        ax.set_yticks(
            y, [textwrap.fill(titles[d], 42) for d in b["doc_ids"]], fontsize=9
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=m, xlabel="Атрибуция, нат")
        ax.legend(fontsize=8)
    axes[0].invert_yaxis()
    emit(study, "56_robustness_example", fig)
