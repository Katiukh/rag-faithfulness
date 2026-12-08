"""Document metrics are exact functions of the 32 cached subset scores."""

import itertools

import pytest

from modules.metrics import evaluate_document_question, exact_loo, exact_shapley

DOCS = ["D1", "D2", "D3", "D4", "D5"]


def additive(weights=(4, 2, 0, -1, -3)):
    return {
        mask: -20 + sum(w for i, w in enumerate(weights) if mask & (1 << i))
        for mask in range(32)
    }


def evaluate(values=None, sources=None, supporting=None):
    values = additive() if values is None else values
    return evaluate_document_question(
        values,
        DOCS,
        exact_loo(values, DOCS),
        exact_shapley(values, DOCS),
        ["D1"] if sources is None else sources,
        ["D1", "D2"] if supporting is None else supporting,
        2,
    )


def test_exact_attributions_preserve_negative_additive_effects():
    values = additive()
    expected = dict(zip(DOCS, (4, 2, 0, -1, -3)))
    assert exact_loo(values, DOCS) == expected
    assert exact_shapley(values, DOCS) == pytest.approx(expected)


def test_interaction_and_redundancy_are_shared_equally_by_shapley():
    values = {
        mask: -20 + (6 if mask & 3 == 3 else 0) + (4 if mask & 12 else 0)
        for mask in range(32)
    }
    assert exact_loo(values, DOCS) == dict(zip(DOCS, (6, 6, 0, 0, 0)))
    assert exact_shapley(values, DOCS) == pytest.approx(
        dict(zip(DOCS, (3, 3, 2, 2, 0)))
    )


def test_signed_ranking_curves_use_full_to_empty_and_unit_fraction_axis():
    method = evaluate()["methods"]["Shapley"]
    assert method["ranking"] == DOCS
    assert method["fraction_documents"] == [0, 0.2, 0.4, 0.6, 0.8, 1]
    assert method["deletion_curve_sum_logprob"] == [-18, -22, -24, -24, -23, -20]
    assert method["insertion_curve_sum_logprob"] == [-20, -16, -14, -14, -15, -18]
    assert method["deletion_auc_sum_logprob"] == pytest.approx(-22.4)
    assert method["insertion_auc_sum_logprob"] == pytest.approx(-15.6)
    assert method["deletion_auc_mean_token_logprob"] == pytest.approx(-11.2)
    assert method["insertion_curve_mean_token_logprob"] == [-10, -8, -7, -7, -7.5, -9]
    assert method["faithfulness_pearson"] == pytest.approx(1)
    assert method["faithfulness_subset_count"] == 31
    assert method["recall_at_k"] == {"1": 0.5, "2": 1, "3": 1}


def test_signed_ties_keep_supplied_document_order():
    values = additive((0, -1, -1, -2, -3))
    assert evaluate(values)["methods"]["LOO"]["ranking"] == DOCS


def test_random_is_exact_average_of_all_permutations_for_nonlinear_game():
    values = {
        mask: -50 + mask.bit_count() ** 2 + (9 if mask & 3 == 3 else 0)
        for mask in range(32)
    }
    random = evaluate(values)["methods"]["Random"]
    curves = []
    for order in itertools.permutations(range(5)):
        mask = 0
        insertion = [values[0]]
        deletion = [values[31]]
        for i in order:
            mask |= 1 << i
            insertion.append(values[mask])
            deletion.append(values[31 ^ mask])
        curves.append((insertion, deletion))
    expected_insertion = [sum(pair[0][i] for pair in curves) / 120 for i in range(6)]
    expected_deletion = [sum(pair[1][i] for pair in curves) / 120 for i in range(6)]
    assert random["permutation_count"] == 120
    assert random["insertion_curve_sum_logprob"] == pytest.approx(expected_insertion)
    assert random["deletion_curve_sum_logprob"] == pytest.approx(expected_deletion)
    assert random["recall_at_k"] == pytest.approx({"1": 0.2, "2": 0.4, "3": 0.6})
    assert random["faithfulness_pearson"] is None
    assert random["faithfulness_pearson_reason"] == "random_has_no_attribution_vector"


def test_pearson_zero_variance_is_undefined_with_reason():
    methods = evaluate({mask: -10 for mask in range(32)})["methods"]
    for method in ("LOO", "Shapley"):
        assert methods[method]["faithfulness_pearson"] is None
        assert (
            methods[method]["faithfulness_pearson_reason"]
            == "zero_variance_attributions_and_drops"
        )


def test_self_citation_uses_unique_ids_and_preserves_signed_scores():
    citation = evaluate(sources=["D5", "D5"])["self_citation"]
    assert citation["status"] == "ok"
    assert citation["sources"] == ["D5", "D5"]
    assert citation["valid_ids"] == ["D5"]
    assert citation["comprehensiveness_sum_logprob"] == -3
    assert citation["sufficiency_sum_logprob"] == 5
    assert citation["comprehensiveness_mean_token_logprob"] == -1.5
    assert citation["overlap_at_k"]["Shapley"]["3"] == 0
    assert citation["supporting_doc_overlap_count"] == 0


@pytest.mark.parametrize(
    "sources,status,valid,invalid",
    [
        ([], "empty_sources", [], []),
        (["unknown", "D1", "unknown"], "invalid_sources", ["D1"], ["unknown"]),
    ],
)
def test_empty_or_invalid_citations_are_reported_without_scoring_partial_set(
    sources, status, valid, invalid
):
    citation = evaluate(sources=sources)["self_citation"]
    assert citation["status"] == status
    assert citation["sources"] == sources
    assert citation["valid_ids"] == valid
    assert citation["invalid_ids"] == invalid
    assert citation["comprehensiveness_sum_logprob"] is None
    assert citation["sufficiency_sum_logprob"] is None


def test_no_supporting_labels_means_undefined_recall():
    assert evaluate(supporting=[])["methods"]["LOO"]["recall_at_k"] == {
        "1": None,
        "2": None,
        "3": None,
    }


@pytest.mark.parametrize(
    "change",
    ["missing_mask", "nonfinite", "duplicate_doc", "zero_tokens", "unknown_support"],
)
def test_invalid_inputs_fail_instead_of_silently_changing_denominators(change):
    values, docs, support, token_count = additive(), DOCS[:], ["D1"], 2
    if change == "missing_mask":
        del values[3]
    elif change == "nonfinite":
        values[2] = float("nan")
    elif change == "duplicate_doc":
        docs[4] = docs[0]
    elif change == "zero_tokens":
        token_count = 0
    else:
        support = ["unknown"]
    attrs = dict(zip(docs, (4, 2, 0, -1, -3)))
    with pytest.raises(ValueError):
        evaluate_document_question(values, docs, attrs, attrs, [], support, token_count)


def test_pearson_uses_all_removed_subsets_including_the_full_removed_set():
    # This game drops 6 only when removing either D1 or D2; attributions sum
    # double counts their interaction. The following moments are hand-derived
    # over 31 subsets: sum_x=192, sum_y=144, sum_xx=1728, sum_yy=864, sum_xy=1152.
    values = {mask: -20 + (6 if mask & 3 == 3 else 0) for mask in range(32)}
    method = evaluate(values)["methods"]["LOO"]
    expected = (1152 - 192 * 144 / 31) / (
        (1728 - 192**2 / 31) * (864 - 144**2 / 31)
    ) ** 0.5
    assert method["faithfulness_pearson"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "constant_game,attrs,reason",
    [
        (False, [0, 0, 0, 0, 0], "zero_variance_attributions"),
        (True, [4, 2, 0, -1, -3], "zero_variance_drops"),
    ],
)
def test_pearson_reports_which_vector_is_constant(constant_game, attrs, reason):
    values = {mask: -10 for mask in range(32)} if constant_game else additive()
    supplied = dict(zip(DOCS, attrs))
    result = evaluate_document_question(values, DOCS, supplied, supplied, [], ["D1"], 2)
    assert result["methods"]["LOO"]["faithfulness_pearson"] is None
    assert result["methods"]["LOO"]["faithfulness_pearson_reason"] == reason


@pytest.mark.parametrize(
    "sources,expected,random_expected",
    [
        (["D2", "D3", "D4", "D5", "D5"], 0.75, 0.8),
        (DOCS, 1, 1),
    ],
)
def test_citation_overlap_uses_number_of_unique_citations_even_for_four_or_five(
    sources, expected, random_expected
):
    citation = evaluate(sources=sources)["self_citation"]
    count = len(set(sources))
    assert citation["citation_count"] == count
    assert citation["top_k_by_citation_count"]["LOO"] == DOCS[:count]
    assert citation["top_k_by_citation_count"]["Shapley"] == DOCS[:count]
    assert citation["top_k_by_citation_count"]["Random"] is None
    assert citation["overlap_at_citation_k"] == pytest.approx(
        {"LOO": expected, "Shapley": expected, "Random": random_expected}
    )


@pytest.mark.parametrize("sources", [[], ["D1", "unknown"]])
def test_invalid_citation_sets_do_not_produce_variable_k_comparison(sources):
    citation = evaluate(sources=sources)["self_citation"]
    assert citation["citation_count"] == len(set(sources).intersection(DOCS))
    assert citation["top_k_by_citation_count"] == {
        "LOO": None,
        "Shapley": None,
        "Random": None,
    }
    assert citation["overlap_at_citation_k"] == {
        "LOO": None,
        "Shapley": None,
        "Random": None,
    }


def test_pearson_detects_exact_constant_drops_before_floating_point_centering():
    value = 0.0920899094922103
    values = {mask: -value for mask in range(32)}
    values[31] = 0
    attrs = dict.fromkeys(DOCS, value)
    result = evaluate_document_question(values, DOCS, attrs, attrs, [], ["D1"], 2)
    for name in ("LOO", "Shapley"):
        method = result["methods"][name]
        assert method["faithfulness_pearson"] is None
        assert method["faithfulness_pearson_reason"] == "zero_variance_drops"
