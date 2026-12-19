"""Regression and independent-reference checks for new test APIs."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import binomtest, chi2, norm

from ibist import (or_2x2_ci, or_2x2_test, or_paired_test, prop_2s_ci,
                   prop_paired_test, prop_test, rr_2x2_ci, rr_2x2_test,
                   rr_paired_test)


@pytest.mark.parametrize("alternative", ["two.sided", "less", "greater"])
def test_one_sample_exact_matches_scipy_binomial(alternative):
    result = prop_test(7, 34, method="exact", alternative=alternative)
    scipy_alternative = ("two-sided" if alternative == "two.sided"
                         else alternative)
    reference = binomtest(7, 34, p=0.5, alternative=scipy_alternative)
    assert result.p_value == pytest.approx(reference.pvalue, abs=1e-14)
    np.testing.assert_allclose(result.conf_int,
                               [reference.proportion_ci().low,
                                reference.proportion_ci().high], atol=1e-12)


@pytest.mark.parametrize("alternative", ["two.sided", "less", "greater"])
@pytest.mark.parametrize("correct", [False, True])
def test_two_sample_score_and_exact_match_reference_values(alternative,
                                                          correct):
    counts, sizes = [8, 4], [20, 20]
    score = prop_test(counts, sizes, alternative=alternative,
                      correct=correct)
    pooled = sum(counts) / sum(sizes)
    difference = counts[0] / sizes[0] - counts[1] / sizes[1]
    if correct:
        observed = np.column_stack((counts, np.array(sizes) - counts))
        expected_table = np.outer(sizes, [pooled, 1 - pooled])
        correction = np.minimum(0.5, np.abs(observed - expected_table))
        statistic = np.sum(np.maximum(
            np.abs(observed - expected_table) - correction, 0)**2 /
            expected_table)
        z = np.sign(difference) * np.sqrt(statistic)
    else:
        z = difference / np.sqrt(
            pooled * (1 - pooled) * sum(1 / np.array(sizes)))
    expected = (2 * norm.sf(abs(z)) if alternative == "two.sided" else
                norm.cdf(z) if alternative == "less" else norm.sf(z))
    assert score.p_value == pytest.approx(expected, abs=1e-13)

    if not correct:
        exact = prop_test(counts, sizes, method="exact",
                          alternative=alternative)
        # exact2x2 score-test reference, null difference 0.
        expected_exact = {"two.sided": 0.230988269186,
                          "less": 1.0,
                          "greater": 0.115494134593}[alternative]
        assert exact.p_value == pytest.approx(expected_exact, abs=1e-7)


@pytest.mark.parametrize("function", [rr_2x2_test, or_2x2_test])
def test_ratio_score_tests_match_difference_score_at_null_one(function):
    table = np.array([[8, 12], [4, 16]])
    for alternative in ("two.sided", "less", "greater"):
        result = function(table, alternative=alternative)
        p = np.array([8 / 20, 4 / 20])
        pooled = 12 / 40
        z = (p[0] - p[1]) / np.sqrt(pooled * (1 - pooled) * (1 / 20 + 1 / 20))
        expected = (2 * norm.sf(abs(z)) if alternative == "two.sided" else
                    norm.cdf(z) if alternative == "less" else norm.sf(z))
        assert result.p_value == pytest.approx(expected, abs=1e-12)
        assert result.statistic == pytest.approx(z, abs=1e-12)
    exact = function(table, method="exact")
    assert exact.p_value == pytest.approx(0.230988269186, abs=1e-7)
    square = function(table, method="exact", tsmethod="square")
    assert square.p_value == pytest.approx(0.230988269186, abs=1e-5)


@pytest.mark.parametrize("function,parameter", [(rr_2x2_test, "ratio"),
                                                  (or_2x2_test, "odds_ratio")])
def test_nonnull_score_statistic_matches_independent_constrained_fit(
        function, parameter):
    table = np.array([[8, 12], [4, 16]])
    n = table.sum(axis=1)
    x = table[:, 0]
    theta = 1.5
    if parameter == "ratio":
        def slope(q):
            probabilities = np.array([theta * q, q])
            derivatives = np.array([theta, 1.0])
            return np.sum(x * derivatives / probabilities -
                          (n - x) * derivatives / (1 - probabilities))

        q = brentq(slope, 1e-12, 1 / theta - 1e-12, xtol=1e-14)
        p1, p2 = theta * q, q
        z = (x[0] / n[0] - theta * x[1] / n[1]) / np.sqrt(
            p1 * (1 - p1) / n[0] + theta**2 * p2 * (1 - p2) / n[1])
    else:
        def slope(q):
            p1 = theta * q / (1 - q + theta * q)
            dp1 = theta / (1 + (theta - 1) * q)**2
            return (x[0] * dp1 / p1 - (n[0] - x[0]) * dp1 / (1 - p1) +
                    x[1] / q - (n[1] - x[1]) / (1 - q))

        q = brentq(slope, 1e-12, 1 - 1e-12, xtol=1e-14)
        p2 = q
        p1 = theta * q / (1 - q + theta * q)
        v1, v2 = n[0] * p1 * (1 - p1), n[1] * p2 * (1 - p2)
        z = (x[0] - n[0] * p1) / np.sqrt(v1 * v2 / (v1 + v2))
    result = function(table, null_value=theta)
    assert result.statistic == pytest.approx(z, rel=2e-7)
    assert result.p_value == pytest.approx(2 * norm.sf(abs(z)), abs=1e-12)


@pytest.mark.parametrize("function", [rr_paired_test, or_paired_test])
@pytest.mark.parametrize("method", ["exact", "score"])
def test_paired_table_tests_use_discordant_pairs(function, method):
    first = function([[20, 12], [4, 2]], method=method)
    second = function([[200, 12], [4, 20]], method=method)
    assert first.p_value == pytest.approx(second.p_value, abs=1e-14)


@pytest.mark.parametrize("alternative", ["two.sided", "less", "greater"])
def test_paired_exact_and_score_match_binomial_and_mcnemar_formulas(alternative):
    b, c, n = 12, 4, 38
    exact = prop_paired_test(b, c, n, method="exact",
                             alternative=alternative)
    scipy_alternative = ("two-sided" if alternative == "two.sided"
                         else alternative)
    expected = binomtest(b, b + c, p=0.5,
                         alternative=scipy_alternative).pvalue
    assert exact.p_value == pytest.approx(expected, abs=1e-14)

    for correct in (False, True):
        score = prop_paired_test(b, c, n, method="score", correct=correct,
                                 alternative=alternative)
        z = np.sign(b - c) * max(abs(b - c) - int(correct), 0) / np.sqrt(b + c)
        expected_score = (2 * norm.sf(abs(z)) if alternative == "two.sided" else
                          norm.cdf(z) if alternative == "less" else norm.sf(z))
        assert score.statistic == pytest.approx(z)
        assert score.p_value == pytest.approx(expected_score, abs=1e-14)
        assert score.statistic**2 == pytest.approx(
            chi2.isf(score.p_value, 1) if alternative == "two.sided" else z**2)


def test_exact_unconditional_boundary_ordering_is_finite():
    result = prop_test([0, 0], [2, 2], method="exact", tsmethod="square")
    assert np.isfinite(result.p_value)
    assert np.all(np.isfinite(result.conf_int))


def test_exact_unconditional_intervals_cover_methods_sides_and_edges():
    table = np.array([[8, 12], [4, 16]])
    prop = prop_2s_ci([8, 4], [20, 20], method="unconditional",
                      tsmethod="square")
    rr = rr_2x2_ci(table, method="unconditional")
    odds = or_2x2_ci(table, method="unconditional")
    for result in (prop, rr, odds):
        low, high = result.conf_int[0]
        assert low <= result.estimate <= high
    assert prop.methods == ("unconditional-square",)
    lower_rr = rr_2x2_ci(table, method="unconditional", side="lower")
    lower_or = or_2x2_ci(table, method="unconditional", side="lower")
    assert np.isposinf(lower_rr.conf_int[0, 1])
    assert np.isposinf(lower_or.conf_int[0, 1])
    boundary = prop_2s_ci([0, 0], [2, 2], method="unconditional",
                          tsmethod="square")
    assert np.all(np.isfinite(boundary.conf_int))
