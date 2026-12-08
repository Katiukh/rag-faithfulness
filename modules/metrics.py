"""Exact document explanation metrics from a fixed-answer subset score cache.

Mask bit i denotes doc_ids[i]. Scores and signed differences use summed answer
log probabilities (nats); mean-token variants divide by the fixed token count.
No metric evaluates a model or changes the answer. Random curves average all
120 rankings. Recall uses the supplied supporting-document benchmark labels."""

from __future__ import annotations

from itertools import permutations
from math import factorial, fsum, isfinite, sqrt


def _validate_game(values: dict[int, float], doc_ids: list[str]) -> None:
    n = len(doc_ids)
    if n < 1 or len(set(doc_ids)) != n:
        raise ValueError("Document IDs must be nonempty and distinct")
    if set(values) != set(range(1 << n)):
        raise ValueError("The score cache must contain every coalition mask")
    if not all(isfinite(value) for value in values.values()):
        raise ValueError("All subset scores must be finite")


def exact_loo(values: dict[int, float], doc_ids: list[str]) -> dict[str, float]:
    """Signed full-context leave-one-document-out effects."""
    _validate_game(values, doc_ids)
    full = (1 << len(doc_ids)) - 1
    return {
        doc: values[full] - values[full ^ (1 << i)] for i, doc in enumerate(doc_ids)
    }


def exact_shapley(values: dict[int, float], doc_ids: list[str]) -> dict[str, float]:
    """Exact signed Shapley values, also supporting six-player duplicate games."""
    _validate_game(values, doc_ids)
    n = len(doc_ids)
    return {
        doc: fsum(
            factorial(mask.bit_count())
            * factorial(n - 1 - mask.bit_count())
            / factorial(n)
            * (values[mask | (1 << i)] - values[mask])
            for mask in range(1 << n)
            if not mask & (1 << i)
        )
        for i, doc in enumerate(doc_ids)
    }


def _curves(
    values: dict[int, float], order: list[int]
) -> tuple[list[float], list[float]]:
    mask = 0
    insertion, deletion = [values[0]], [values[31]]
    for i in order:
        mask |= 1 << i
        insertion.append(values[mask])
        deletion.append(values[31 ^ mask])
    return insertion, deletion


def _curve_metrics(
    insertion: list[float], deletion: list[float], token_count: int
) -> dict:
    output = {"fraction_documents": [i / 5 for i in range(6)]}
    for name, curve in (("insertion", insertion), ("deletion", deletion)):
        auc = sum((a + b) / 2 / 5 for a, b in zip(curve, curve[1:]))
        output[f"{name}_curve_sum_logprob"] = curve
        output[f"{name}_auc_sum_logprob"] = auc
        output[f"{name}_curve_mean_token_logprob"] = [v / token_count for v in curve]
        output[f"{name}_auc_mean_token_logprob"] = auc / token_count
    return output


def _faithfulness(
    values: dict[int, float], doc_ids: list[str], attributions: dict[str, float]
) -> tuple[float | None, str | None]:
    sums, drops = [], []
    for removed in range(1, 32):
        sums.append(
            sum(
                attributions[doc] for i, doc in enumerate(doc_ids) if removed & (1 << i)
            )
        )
        drops.append(values[31] - values[31 ^ removed])
    # A rounded mean of identical floats can differ from every observation.
    # Detect exact constants before centering to avoid spurious correlation.
    constant_sum = max(sums) == min(sums)
    constant_drop = max(drops) == min(drops)
    if constant_sum or constant_drop:
        reason = (
            "zero_variance_attributions_and_drops"
            if constant_sum and constant_drop
            else "zero_variance_attributions"
            if constant_sum
            else "zero_variance_drops"
        )
        return None, reason
    mean_sum, mean_drop = sum(sums) / 31, sum(drops) / 31
    centered_sums = [value - mean_sum for value in sums]
    centered_drops = [value - mean_drop for value in drops]
    var_sum = sum(value**2 for value in centered_sums)
    var_drop = sum(value**2 for value in centered_drops)
    if var_sum == 0 or var_drop == 0:
        reason = (
            "zero_variance_attributions_and_drops"
            if var_sum == var_drop == 0
            else "zero_variance_attributions"
            if var_sum == 0
            else "zero_variance_drops"
        )
        return None, reason
    correlation = sum(x * y for x, y in zip(centered_sums, centered_drops)) / sqrt(
        var_sum * var_drop
    )
    return max(-1.0, min(1.0, correlation)), None


def evaluate_document_question(
    values: dict[int, float],
    doc_ids: list[str],
    loo: dict[str, float],
    shapley: dict[str, float],
    sources: list[str],
    supporting_doc_ids: list[str],
    token_count: int,
) -> dict:
    """Evaluate LOO, Shapley, exact-random rankings and answer self-citations.

    Ranking is by descending signed attribution, with input document order as
    the tie breaker. Pearson uses all 31 nonempty removed subsets. Random has
    no attribution vector, so its attribution-sum Pearson is undefined.
    Self-citation overlap_at_citation_k uses k = number of unique citations:
    |cited intersect top-k|/k (both precision and recall for equal-sized sets).
    Fixed overlap@1,2,3 remains available as a separate diagnostic. Unknown
    citations are retained and invalidate citation scores for the question.
    """
    if len(doc_ids) != 5:
        raise ValueError("Explanation metrics require exactly five documents")
    _validate_game(values, doc_ids)
    if (
        isinstance(token_count, bool)
        or not isinstance(token_count, int)
        or token_count <= 0
    ):
        raise ValueError("token_count must be a positive integer")
    for name, attrs in (("LOO", loo), ("Shapley", shapley)):
        if set(attrs) != set(doc_ids) or not all(isfinite(v) for v in attrs.values()):
            raise ValueError(
                f"{name} must contain finite values for exactly the five documents"
            )
    support = set(supporting_doc_ids)
    if not support.issubset(doc_ids):
        raise ValueError("Supporting-document labels contain unknown document IDs")
    methods = {}
    for name, attrs in (("LOO", loo), ("Shapley", shapley)):
        ranking = sorted(doc_ids, key=lambda doc: -attrs[doc])
        insertion, deletion = _curves(values, [doc_ids.index(doc) for doc in ranking])
        pearson, reason = _faithfulness(values, doc_ids, attrs)
        methods[name] = {
            **_curve_metrics(insertion, deletion, token_count),
            "ranking": ranking,
            "attributions": dict(attrs),
            "faithfulness_pearson": pearson,
            "faithfulness_pearson_reason": reason,
            "faithfulness_subset_count": 31,
            "recall_at_k": {
                str(k): len(support.intersection(ranking[:k])) / len(support)
                if support
                else None
                for k in (1, 2, 3)
            },
        }
    random_curves = [_curves(values, order) for order in permutations(range(5))]
    insertion = [sum(pair[0][i] for pair in random_curves) / 120 for i in range(6)]
    deletion = [sum(pair[1][i] for pair in random_curves) / 120 for i in range(6)]
    methods["Random"] = {
        **_curve_metrics(insertion, deletion, token_count),
        "ranking": None,
        "attributions": None,
        "permutation_count": 120,
        "faithfulness_pearson": None,
        "faithfulness_pearson_reason": "random_has_no_attribution_vector",
        "faithfulness_subset_count": 31,
        "recall_at_k": {str(k): k / 5 if support else None for k in (1, 2, 3)},
    }
    valid = list(dict.fromkeys(source for source in sources if source in doc_ids))
    invalid = list(dict.fromkeys(source for source in sources if source not in doc_ids))
    status = "invalid_sources" if invalid else "ok" if valid else "empty_sources"
    citation = {
        "status": status,
        "sources": list(sources),
        "valid_ids": valid,
        "invalid_ids": invalid,
    }
    cited_mask = sum(1 << doc_ids.index(doc) for doc in valid)
    comprehensiveness = values[31] - values[31 ^ cited_mask] if status == "ok" else None
    sufficiency = values[31] - values[cited_mask] if status == "ok" else None
    citation.update(
        {
            "citation_count": len(valid),
            "top_k_by_citation_count": {
                name: method["ranking"][: len(valid)]
                if status == "ok" and method["ranking"] is not None
                else None
                for name, method in methods.items()
            },
            "overlap_at_citation_k": {
                name: (
                    len(set(valid).intersection(method["ranking"][: len(valid)]))
                    / len(valid)
                    if method["ranking"] is not None
                    else len(valid) / 5
                )
                if status == "ok"
                else None
                for name, method in methods.items()
            },
            "comprehensiveness_sum_logprob": comprehensiveness,
            "sufficiency_sum_logprob": sufficiency,
            "comprehensiveness_mean_token_logprob": comprehensiveness / token_count
            if comprehensiveness is not None
            else None,
            "sufficiency_mean_token_logprob": sufficiency / token_count
            if sufficiency is not None
            else None,
            "overlap_at_k": {
                name: {
                    str(k): (
                        len(set(valid).intersection(method["ranking"][:k])) / k
                        if method["ranking"] is not None
                        else len(valid) / 5
                    )
                    if status == "ok"
                    else None
                    for k in (1, 2, 3)
                }
                for name, method in methods.items()
            },
            "supporting_doc_overlap_count": len(support.intersection(valid))
            if status == "ok"
            else None,
            "supporting_doc_recall": len(support.intersection(valid)) / len(support)
            if status == "ok" and support
            else None,
        }
    )
    return {"methods": methods, "self_citation": citation}
