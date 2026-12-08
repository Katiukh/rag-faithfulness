"""Shared, deterministic figure style and document-level research figures."""

from __future__ import annotations

import textwrap
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .analysis import GROUPS, METHODS, subset

COLORS = {
    "LOO": "#2878b5",
    "Shapley": "#e58b24",
    "Random": "#737373",
    True: "#268575",
    False: "#b54f68",
    "supporting": "#346da7",
    "distractor": "#9a9a9a",
    "Deletion": "#2878b5",
    "Control": "#737373",
    "Counterfactual": "#e58b24",
    "Nonsensical": "#8856a7",
    "y": "#2878b5",
    "y_star": "#268575",
    "y_prime": "#e58b24",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "savefig.facecolor": "white",
        }
    )


def emit(study: dict[str, Any], name: str, fig: Figure) -> None:
    dest = study.get(
        "figure_dir", study.get("results_dir", study["root"] / "results") / "figures"
    )
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / (name + ".png"), dpi=220, bbox_inches="tight")
    fig.savefig(dest / (name + ".svg"), bbox_inches="tight")
    plt.show()
    plt.close(fig)


def boxes(
    ax: Axes, groups: Any, ylabel: str = "Атрибуция, нат", zero: bool = True
) -> None:
    """groups: (label, values, color); retain all finite observations/outliers."""
    rng = np.random.default_rng(42)
    for i, (label, values, color) in enumerate(groups, 1):
        vals = np.asarray(
            [v for v in values if v is not None and np.isfinite(v)], dtype=float
        )
        if len(vals):
            bp = ax.boxplot(
                [vals],
                positions=[i],
                widths=0.52,
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
                medianprops={"color": "black", "linewidth": 1.2},
            )
            bp["boxes"][0].set(facecolor=color, alpha=0.25, edgecolor=color)
            ax.scatter(
                i + rng.uniform(-0.17, 0.17, len(vals)),
                vals,
                color=color,
                s=15,
                alpha=0.65,
                zorder=3,
                linewidths=0,
            )
        ax.text(
            i,
            0.98,
            f"n={len(vals)}",
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            fontsize=8,
        )
    ax.set_xticks(range(1, len(groups) + 1), [g[0] for g in groups])
    ax.set_ylabel(ylabel)
    ax.margins(x=0.12, y=0.15)
    if zero:
        ax.axhline(0, color="black", lw=0.8, alpha=0.55)


def reference_scatter(
    ax: Axes,
    x: Any,
    y: str,
    xlabel: str,
    ylabel: str,
    colors: Any = None,
    diagonal: bool = True,
) -> None:
    ax.scatter(x, y, c=colors, s=28, alpha=0.75, edgecolors="white", linewidths=0.3)
    if diagonal and len(x):
        low = min(min(x), min(y))
        high = max(max(x), max(y))
        pad = (high - low) * 0.04 or 1
        ax.plot(
            [low - pad, high + pad],
            [low - pad, high + pad],
            color="grey",
            ls="--",
            lw=1,
        )
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax.axvline(0, color="black", lw=0.7, alpha=0.5)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def correctness_legend(ax: Axes) -> None:
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=COLORS[c], label=label)
            for c, label in [(True, "Верные"), (False, "Неверные")]
        ],
        fontsize=9,
    )


def model_quality(study: dict[str, Any]) -> None:
    vals = [sum(r["is_correct"] == c for r in study["reviewed"]) for c in (True, False)]
    fig, ax = plt.subplots(figsize=(5, 2.7), layout="constrained")
    bars = ax.bar(
        ["Верные", "Неверные"], vals, color=[COLORS[True], COLORS[False]], width=0.55
    )
    ax.bar_label(bars)
    ax.set(
        ylabel="Количество вопросов",
        title="Правильность исходных ответов: ручная оценка",
    )
    ax.set_ylim(0, max(vals) * 1.15)
    emit(study, "00_model_correctness", fig)


def document_attributions(study: dict[str, Any]) -> None:
    df = study["attributions"]
    all_values = np.r_[df.LOO, df.Shapley]
    bins = np.linspace(all_values.min(), all_values.max(), 26)
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.8), sharex=True, sharey=True, layout="constrained"
    )
    for ax, method in zip(axes, ["LOO", "Shapley"]):
        for correct, label in [(True, "Верные"), (False, "Неверные")]:
            frame = subset(df, correct)
            v = frame[method].to_numpy()
            ax.hist(
                v,
                bins=bins,
                weights=np.ones(len(v)) / len(v),
                histtype="step",
                lw=2,
                color=COLORS[correct],
                label=f"{label}: {len(v)} док., {frame.question_id.nunique()} вопр.",
            )
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=method, xlabel="Атрибуция, нат")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Доля документов внутри группы")
    emit(study, "11_attribution_distributions", fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, correct in zip(axes, [True, False]):
        f = subset(df, correct)
        boxes(
            ax,
            [
                (
                    method + "\n" + label,
                    f[f.supporting == support][method],
                    COLORS[method],
                )
                for method in ["LOO", "Shapley"]
                for support, label in [(True, "Опорные"), (False, "Отвлекающие")]
            ],
        )
        ax.set_title("Верные ответы" if correct else "Неверные ответы")
    emit(study, "11_supporting_attributions", fig)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    reference_scatter(
        ax,
        df.LOO.to_numpy(),
        df.Shapley.to_numpy(),
        "LOO, нат",
        "Shapley, нат",
        [COLORS["supporting" if v else "distractor"] for v in df.supporting],
    )
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=COLORS[k], label=label)
            for k, label in [("supporting", "Опорные"), ("distractor", "Отвлекающие")]
        ]
    )
    ax.set_title("Атрибуции отдельных документов")
    emit(study, "11_loo_vs_shapley", fig)
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    rank = study["rank_agreement"]
    for c, label in [(True, "Верные"), (False, "Неверные")]:
        f = subset(rank, c)
        v = f.spearman.dropna().to_numpy()
        ax.hist(
            v,
            bins=np.linspace(-1, 1, 13),
            weights=np.ones(len(v)) / len(v) if len(v) else [],
            histtype="step",
            lw=2,
            color=COLORS[c],
            label=f"{label}: N={len(v)}, неопр.={f.spearman.isna().sum()}",
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set(
        xlabel="Корреляция Спирмена",
        ylabel="Доля вопросов внутри группы",
        title="Согласованность знаковых ранжирований LOO и Shapley",
    )
    ax.legend(fontsize=8)
    emit(study, "11_ranking_agreement", fig)


def contrastive_attributions(study: dict[str, Any]) -> None:
    df = study["contrastive"]
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    boxes(
        ax,
        [
            (
                label,
                df[df.supporting == support].contrastive,
                COLORS["supporting" if support else "distractor"],
            )
            for support, label in [(True, "Опорные"), (False, "Отвлекающие")]
        ],
        ylabel="Контрастивная атрибуция, нат",
    )
    ax.set_title(
        f"Контрастивная атрибуция: {sum(not record['is_correct'] for record in study['docs'])} неверных ответов"
    )
    emit(study, "12_contrastive_distributions", fig)
    rows = [r for r in study["docs"] if not r["is_correct"]]
    mat = np.array([[r["contrastive"]["loo"][d] for d in r["doc_ids"]] for r in rows])
    limit = np.abs(mat).max() or 1
    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(5), rows[0]["doc_ids"])
    ax.set_yticks(
        range(len(rows)),
        [textwrap.shorten(r["question"], width=69, placeholder="…") for r in rows],
        fontsize=8,
    )
    for i, r in enumerate(rows):
        for j, d in enumerate(r["doc_ids"]):
            mark = (
                "S" if d in study["byq"][r["question_id"]]["supporting_doc_ids"] else ""
            ) + ("C" if d in r["sources"] else "")
            if mark:
                ax.text(
                    j,
                    i,
                    mark,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(mat[i, j]) > limit * 0.55 else "black",
                )
    ax.set_title("Контрастивные атрибуции: S — опорный документ; C — цитата")
    fig.colorbar(im, ax=ax, label="Контрастивная атрибуция, нат")
    emit(study, "12_contrastive_heatmap", fig)


def self_citation(study: dict[str, Any]) -> None:
    rows = study["docs"]
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    for correct, label in [(True, "Верные"), (False, "Неверные")]:
        vals = [
            r["metrics"]["self_citation"]["citation_count"]
            for r in rows
            if r["is_correct"] == correct
        ]
        counts = np.bincount(vals, minlength=6) / len(vals)
        x = np.arange(6) + (-0.18 if correct else 0.18)
        ax.bar(x, counts, width=0.36, color=COLORS[correct], label=label)
    ax.set(
        xticks=range(6),
        xlabel="Число уникальных валидных источников",
        ylabel="Доля вопросов внутри группы",
        title="Число источников в исходном ответе",
    )
    ax.legend()
    emit(study, "13_citation_counts", fig)
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    vals = []
    for _, label, c in GROUPS:
        v = [
            r["metrics"]["self_citation"]["supporting_doc_recall"]
            for r in rows
            if c is None or r["is_correct"] == c
        ]
        vals.append(np.mean([x for x in v if x is not None]))
    ax.bar(
        [g[1] for g in GROUPS],
        vals,
        color=["#737373", COLORS[True], COLORS[False]],
        width=0.55,
    )
    ax.set(
        ylim=(0, 1.05),
        ylabel="Средний Recall, доля",
        title="Полнота цитирования опорных документов",
    )
    emit(study, "13_citation_support_recall", fig)
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for i, method in enumerate(METHODS):
        vals = []
        for _, label, c in GROUPS:
            v = [
                r["metrics"]["self_citation"]["overlap_at_citation_k"][method]
                for r in rows
                if c is None or r["is_correct"] == c
            ]
            vals.append(np.mean([x for x in v if x is not None]))
        ax.bar(
            np.arange(3) + (i - 1) * 0.23,
            vals,
            0.23,
            color=COLORS[method],
            label=method,
        )
    ax.set(
        xticks=range(3),
        xticklabels=[g[1] for g in GROUPS],
        ylim=(0, 1.08),
        ylabel="Среднее пересечение / k, доля",
        title="Самоцитирование и top-k: k = число валидных цитат",
    )
    ax.legend()
    emit(study, "13_citation_topk_overlap", fig)
    df = study["attributions"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, method in zip(axes, ["LOO", "Shapley"]):
        boxes(
            ax,
            [
                (label, df[df.cited == c][method], COLORS[method] if c else "#9a9a9a")
                for c, label in [(True, "Процитированы"), (False, "Не процитированы")]
            ],
        )
        ax.set_title(method)
    emit(study, "13_cited_attributions", fig)


def explanation_quality(study: dict[str, Any], section: str) -> None:
    rows = study["docs"]
    if section == "auc":
        for kind, name in [("deletion", "Удаление"), ("insertion", "Добавление")]:
            fig, axes = plt.subplots(
                1, 3, figsize=(13, 3.7), sharex=True, sharey=True, layout="constrained"
            )
            for ax, (_, label, correct) in zip(axes, GROUPS):
                selected = [
                    r for r in rows if correct is None or r["is_correct"] == correct
                ]
                for method in METHODS:
                    y = np.array(
                        [
                            r["metrics"]["methods"][method][kind + "_curve_sum_logprob"]
                            for r in selected
                        ]
                    )
                    x = np.arange(6) / 5
                    avg = y.mean(0)
                    sd = y.std(0, ddof=0)
                    ax.plot(x, avg, color=COLORS[method], label=method, lw=2)
                    ax.fill_between(
                        x, avg - sd, avg + sd, color=COLORS[method], alpha=0.1
                    )
                ax.set(title=f"{label}: N={len(selected)}", xlabel="Доля документов")
                ax.axhline(0, color="black", lw=0.6)
            axes[0].set_ylabel("Сумма log-probabilities, нат")
            axes[-1].legend(fontsize=8)
            fig.suptitle(name + " документов: среднее ± SD по вопросам")
            emit(study, "31_" + kind + "_curves", fig)
        fig, axes = plt.subplots(
            1, 2, figsize=(12, 4), sharey=True, layout="constrained"
        )
        for ax, kind in zip(axes, ["deletion", "insertion"]):
            boxes(
                ax,
                [
                    (
                        m + "\n" + label,
                        [
                            r["metrics"]["methods"][m][kind + "_auc_sum_logprob"]
                            for r in rows
                            if r["is_correct"] == c
                        ],
                        COLORS[m],
                    )
                    for m in METHODS
                    for c, label in [(True, "Верные"), (False, "Неверные")]
                ],
                ylabel="AUC, нат",
            )
            ax.set_title("Deletion AUC" if kind == "deletion" else "Insertion AUC")
        emit(study, "31_auc_distributions", fig)
    elif section == "faithfulness":
        fig, axes = plt.subplots(
            1, 3, figsize=(11, 3.8), sharey=True, layout="constrained"
        )
        for ax, (_, label, correct) in zip(axes, GROUPS):
            selected = [
                r for r in rows if correct is None or r["is_correct"] == correct
            ]
            boxes(
                ax,
                [
                    (
                        m,
                        [
                            r["metrics"]["methods"][m]["faithfulness_pearson"]
                            for r in selected
                        ],
                        COLORS[m],
                    )
                    for m in ["LOO", "Shapley"]
                ],
                ylabel="Корреляция Пирсона",
            )
            ax.set_title(label)
        emit(study, "32_faithfulness", fig)
    elif section == "recall":
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        for i, m in enumerate(METHODS):
            vals = [
                np.mean(
                    [r["metrics"]["methods"][m]["recall_at_k"][str(k)] for r in rows]
                )
                for k in (1, 2, 3)
            ]
            axes[0].plot([1, 2, 3], vals, marker="o", color=COLORS[m], label=m)
            split = [
                np.mean(
                    [
                        r["metrics"]["methods"][m]["recall_at_k"]["2"]
                        for r in rows
                        if r["is_correct"] == c
                    ]
                )
                for c in [True, False]
            ]
            axes[1].bar(
                np.arange(2) + (i - 1) * 0.23, split, 0.23, color=COLORS[m], label=m
            )
        axes[0].set(
            xticks=[1, 2, 3],
            xlabel="k",
            ylabel="Средний Recall@k, доля",
            title="Полнота опорных документов",
        )
        axes[0].legend()
        axes[1].set(
            xticks=[0, 1],
            xticklabels=["Верные", "Неверные"],
            ylabel="Средний Recall@2, доля",
            title="Recall@2 по правильности ответа",
        )
        axes[1].legend()
        for ax in axes:
            ax.set_ylim(0, 1.06)
        emit(study, "33_recall", fig)
    elif section == "citation":
        fig, axes = plt.subplots(
            1, 2, figsize=(9, 4), sharey=True, layout="constrained"
        )
        for ax, key, label in zip(
            axes,
            ["comprehensiveness_sum_logprob", "sufficiency_sum_logprob"],
            ["Comprehensiveness", "Sufficiency"],
        ):
            boxes(
                ax,
                [
                    (
                        title,
                        [
                            r["metrics"]["self_citation"][key]
                            for r in rows
                            if r["is_correct"] == c
                        ],
                        COLORS[c],
                    )
                    for c, title in [(True, "Верные"), (False, "Неверные")]
                ],
                ylabel=label + ", нат",
            )
            ax.set_title(label + " самоцитирования")
        emit(study, "34_citation_quality", fig)
