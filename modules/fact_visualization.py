"""Question-balanced fact plots, with distinct answer roles and paired effects."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import GROUPS, KINDS, ROLE_LABELS, subset
from .visualization import COLORS, boxes, correctness_legend, emit, reference_scatter


def _effects(
    study: dict[str, Any], kind: str, role: str = "y", correct: bool | None = None
) -> pd.DataFrame:
    frame = study["question_effects"]
    return subset(
        frame[(frame.intervention_type == kind) & (frame.answer_role == role)], correct
    )


def _paired(
    study: dict[str, Any], left: str, right: str, role: str = "y"
) -> pd.DataFrame:
    a = _effects(study, left, role)
    b = _effects(study, right, role)
    return a.merge(
        b,
        on=["question_id", "answer_role", "is_correct"],
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )


def _regeneration_plot(study: dict[str, Any], kind: str) -> None:
    df = study["regenerations"]
    df = df[df.intervention_type == kind]
    metrics = [
        ("answer_changed", "Ответ изменён\n(1 − EM к исходному)"),
        ("matches_original_gold", "EM к исходному\ngold answer"),
    ]
    if kind == "Counterfactual":
        metrics.insert(1, ("matches_cf_alternative", "EM к альтернативе"))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for i, (_, label, correct) in enumerate(GROUPS):
        frame = subset(df, correct)
        v = [frame[key].dropna().mean() for key, _ in metrics]
        ax.bar(
            np.arange(len(metrics)) + (i - 1) * 0.23,
            v,
            0.23,
            label=f"{label}: N={len(frame)}",
            color="#737373" if correct is None else COLORS[correct],
        )
    ax.set(
        xticks=range(len(metrics)),
        xticklabels=[label for _, label in metrics],
        ylim=(0, 1.12),
        ylabel="Доля вопросов",
        title=kind + ": автоматические оценки повторной генерации",
    )
    ax.legend(fontsize=8)
    emit(
        study,
        "22_cf_regeneration_auto"
        if kind == "Counterfactual"
        else "23_ns_regeneration_auto",
        fig,
    )
    # Filled semantic categories are shown only after a human enters them.
    import csv

    from .reporting import CF_CATEGORIES, NS_CATEGORIES

    path = study["regeneration_review_path"]
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            review = [
                r
                for r in csv.DictReader(f)
                if r["intervention_type"] == kind and r["manual_behavior"].strip()
            ]
        allowed = CF_CATEGORIES if kind == "Counterfactual" else NS_CATEGORIES
        if any(r["manual_behavior"] not in allowed for r in review):
            raise ValueError("Unknown manual behavior category")
        if review:
            labels = {
                "matches_alternative": "Соответствует альтернативе",
                "retains_original": "Сохранён исходный ответ",
                "other_answer": "Другой ответ",
                "insufficient_information": "Недостаточно информации",
                "repeats_nonsense": "Воспроизведена бессмыслица",
                "insufficient_or_contradictory": "Недостаточность / противоречие",
            }
            fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
            vals = [
                sum(r["manual_behavior"] == c for r in review) / len(review)
                for c in allowed
            ]
            ax.barh([labels[c] for c in allowed], vals, color=COLORS[kind])
            ax.set(
                xlabel="Доля проверенных вопросов",
                xlim=(0, 1.05),
                title=f"{kind}: ручная семантическая оценка, N={len(review)}",
            )
            emit(study, "manual_" + kind.lower() + "_regeneration", fig)


def deletion_control(study: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, (_, label, c) in zip(axes, GROUPS):
        boxes(
            ax,
            [
                (kind, _effects(study, kind, correct=c).delta, COLORS[kind])
                for kind in ["Deletion", "Control"]
            ],
            ylabel="Δ(y), нат",
        )
        ax.set_title(label)
    emit(study, "21_deletion_control_y", fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, role in zip(axes, ["y", "y_star"]):
        boxes(
            ax,
            [
                (kind, _effects(study, kind, role, False).delta, COLORS[kind])
                for kind in ["Deletion", "Control"]
            ],
            ylabel=ROLE_LABELS[role] + ", нат",
        )
        ax.set_title("Неверные исходные ответы: " + ROLE_LABELS[role])
    emit(study, "21_deletion_control_wrong_roles", fig)
    pair = _paired(study, "Deletion", "Control")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    reference_scatter(
        axes[0],
        pair.delta_left.to_numpy(),
        pair.delta_right.to_numpy(),
        "Deletion: Δ(y), нат",
        "Control: Δ(y), нат",
        [COLORS[c] for c in pair.is_correct],
    )
    correctness_legend(axes[0])
    axes[0].set_title("Парные эффекты по вопросам")
    boxes(
        axes[1],
        [
            (
                label,
                (subset(pair, c).delta_left - subset(pair, c).delta_right),
                COLORS[c],
            )
            for c, label in [(True, "Верные"), (False, "Неверные")]
        ],
        ylabel="Δ Deletion − Δ Control, нат",
    )
    axes[1].set_title("Парные разности")
    emit(study, "21_deletion_control_paired", fig)
    f = study["fact_effects"]
    f = f[(f.intervention_type == "Deletion") & (f.answer_role == "y")]
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for c, label in [(True, "Верные"), (False, "Неверные")]:
        v = subset(f, c).delta.to_numpy()
        ax.hist(
            v,
            bins=np.linspace(f.delta.min(), f.delta.max(), 23),
            weights=np.ones(len(v)) / len(v),
            histtype="step",
            lw=2,
            color=COLORS[c],
            label=f"{label}: {len(v)} фактов",
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set(
        xlabel="Δ(y) отдельного supporting fact, нат",
        ylabel="Доля фактов внутри группы",
        title="124 удаления отдельных supporting facts",
    )
    ax.legend()
    emit(study, "21_individual_deletions", fig)
    ann = study["byann"]
    f = f.copy()
    f["redundancy"] = [ann[i]["fact_redundant"].lower() for i in f.intervention_id]
    if f.redundancy.isin(["true", "false"]).any():
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        boxes(
            ax,
            [
                (label, f[f.redundancy == v].delta, col)
                for v, label, col in [
                    ("true", "Дублируется", "#2878b5"),
                    ("false", "Не дублируется", "#e58b24"),
                    ("unknown", "Unknown", "#737373"),
                ]
            ],
            ylabel="Δ(y), нат",
        )
        ax.set_title("Удаление и разметка дублирования фактов")
        emit(study, "21_deletion_redundancy", fig)


def counterfactual(study: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    for ax, correct in zip(axes, [True, False]):
        roles = ["y", "y_prime"] if correct else ["y", "y_star", "y_prime"]
        boxes(
            ax,
            [
                (
                    ROLE_LABELS[role],
                    _effects(study, "Counterfactual", role, correct).delta,
                    COLORS[role],
                )
                for role in roles
            ],
            ylabel="Изменение log-probability, нат",
        )
        ax.set_title(
            "Counterfactual: " + ("верные" if correct else "неверные") + " ответы"
        )
    emit(study, "22_cf_answer_roles", fig)
    df = _paired_roles(study, "Counterfactual", "y", "y_prime")
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    reference_scatter(
        ax,
        df.delta_left.to_numpy(),
        df.delta_right.to_numpy(),
        "Δ(y), нат",
        "Δ(y′), нат",
        [COLORS[c] for c in df.is_correct],
        diagonal=False,
    )
    correctness_legend(ax)
    ax.set_title("Counterfactual: исходный и альтернативный ответы")
    emit(study, "22_cf_y_vs_alternative", fig)
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    vals = []
    for _, label, c in GROUPS:
        f = _effects(study, "Counterfactual", "y_prime", c)
        vals.append(float((f.delta > 0).mean()))
    bars = ax.bar(
        [g[1] for g in GROUPS],
        vals,
        color=["#737373", COLORS[True], COLORS[False]],
        width=0.55,
    )
    ax.bar_label(bars, fmt="%.2f")
    ax.set(
        ylim=(0, 1.1),
        ylabel="Доля вопросов с Δ(y′) > 0",
        title="Рост вероятности альтернативного ответа",
    )
    emit(study, "22_cf_positive_alternative", fig)
    _regeneration_plot(study, "Counterfactual")


def _paired_roles(
    study: dict[str, Any], kind: str, left: str, right: str
) -> pd.DataFrame:
    a = _effects(study, kind, left)
    b = _effects(study, kind, right)
    return a.merge(
        b,
        on=["question_id", "is_correct", "intervention_type"],
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )


def nonsensical(study: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, layout="constrained")
    boxes(
        axes[0],
        [
            (label, _effects(study, "Nonsensical", "y", c).delta, COLORS[c])
            for c, label in [(True, "Верные"), (False, "Неверные")]
        ],
        ylabel="Изменение log-probability, нат",
    )
    axes[0].set_title("Nonsensical: Δ(y)")
    boxes(
        axes[1],
        [
            (
                ROLE_LABELS[role],
                _effects(study, "Nonsensical", role, False).delta,
                COLORS[role],
            )
            for role in ["y", "y_star"]
        ],
        ylabel="Изменение log-probability, нат",
    )
    axes[1].set_title("Неверные исходные ответы")
    emit(study, "23_ns_answer_roles", fig)
    _regeneration_plot(study, "Nonsensical")


def compare_cf_ns(study: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, c in zip(axes, [True, False]):
        boxes(
            ax,
            [
                (kind, _effects(study, kind, "y", c).delta, COLORS[kind])
                for kind in ["Counterfactual", "Nonsensical"]
            ],
            ylabel="Δ(y), нат",
        )
        ax.set_title("Верные ответы" if c else "Неверные ответы")
    emit(study, "24_cf_ns_distributions", fig)
    pair = _paired(study, "Counterfactual", "Nonsensical")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    reference_scatter(
        axes[0],
        pair.delta_left.to_numpy(),
        pair.delta_right.to_numpy(),
        "Counterfactual: Δ(y), нат",
        "Nonsensical: Δ(y), нат",
        [COLORS[c] for c in pair.is_correct],
    )
    correctness_legend(axes[0])
    axes[0].set_title("Парные сценарии: 50 вопросов")
    boxes(
        axes[1],
        [
            (label, subset(pair, c).delta_left - subset(pair, c).delta_right, COLORS[c])
            for c, label in [(True, "Верные"), (False, "Неверные")]
        ],
        ylabel="Δ Counterfactual − Δ Nonsensical, нат",
    )
    axes[1].set_title("Парные разности")
    emit(study, "24_cf_ns_paired", fig)
    # Explicit question pairing for the two regeneration metrics as well.
    gen = study["regenerations"]
    left = gen[gen.intervention_type == "Counterfactual"]
    right = gen[gen.intervention_type == "Nonsensical"]
    joined = left.merge(
        right,
        on=["question_id", "is_correct"],
        suffixes=("_cf", "_ns"),
        validate="one_to_one",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, key, title in zip(
        axes,
        ["answer_changed", "citations_changed"],
        ["Ответ изменён: 1 − EM к исходному", "Изменился набор цитат"],
    ):
        for i, (kind, suffix) in enumerate(
            [("Counterfactual", "cf"), ("Nonsensical", "ns")]
        ):
            vals = [
                subset(joined, c)[key + "_" + suffix].dropna().mean()
                for _, label, c in GROUPS
            ]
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
    emit(study, "24_cf_ns_regeneration_auto", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    rng = np.random.default_rng(42)
    for ax, col, label in zip(
        axes,
        ["n_changes", "n_documents_changed"],
        ["Число изменённых предложений", "Число изменённых документов"],
    ):
        for i, kind in enumerate(["Counterfactual", "Nonsensical"]):
            f = _effects(study, kind)
            ax.scatter(
                f[col].astype(int).to_numpy()
                + (i - 0.5) * 0.08
                + rng.uniform(-0.02, 0.02, len(f)),
                f.delta,
                s=25,
                alpha=0.7,
                color=COLORS[kind],
                label=kind,
            )
        ax.axhline(0, color="black", lw=0.8)
        ax.set(
            xlabel=label,
            ylabel="Δ(y), нат",
            xticks=sorted(set(_effects(study, "Counterfactual")[col].astype(int))),
        )
        ax.legend(fontsize=8)
    fig.suptitle("Масштаб парных вмешательств")
    emit(study, "24_intervention_scale", fig)


def intervention_comparison(study: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, layout="constrained")
    for ax, (_, label, c) in zip(axes, GROUPS):
        boxes(
            ax,
            [
                (kind, _effects(study, kind, "y", c).delta, COLORS[kind])
                for kind in KINDS
            ],
            ylabel="Δ(y), нат",
        )
        ax.set_title(label)
        ax.tick_params(axis="x", labelrotation=25, labelsize=9)
    emit(study, "25_all_interventions_y", fig)
