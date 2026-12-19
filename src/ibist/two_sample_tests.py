"""Score and exact tests for two independent binary risks."""

import math
from numbers import Real

import numpy as np

from ._unconditional import (_exact_unconditional_score,
                             _unconditional_score_stat)
from .contingency import TestResult
from .odds_ratio import _validate_table
from .proportions import _normal_pvalue


def rr_2x2_test(x, *, null_value=1.0, alternative="two.sided",
                method="score", tsmethod="central"):
    """Test a risk ratio in two independent samples.

    Parameters
    ----------
    x : array_like, shape (2, 2)
        Rows are samples; columns contain events and non-events.
    null_value : positive float, default 1.0
        Risk ratio under the null hypothesis.
    alternative : {"two.sided", "less", "greater"}, default "two.sided"
        Direction for the first-row risk divided by the second-row risk.
    method : {"score", "exact"}, default "score"
        Use an asymptotic score test or unconditional score-tail enumeration.
    tsmethod : {"central", "square"}, default "central"
        Two-sided ordering for the exact test.

    Returns
    -------
    TestResult
        Test statistic, p-value, observed risk ratio, and null value.

    Notes
    -----
    Exact inference enumerates the product-binomial sample space and
    evaluates inclusive score tails on a 100-point grid over the nuisance
    risk under the null. Central two-sided inference doubles the smaller of
    the separately maximized tails; ties contribute to both tails.
    Enumeration is limited to one million possible tables.

    References
    ----------
    Miettinen and Nurminen (1985), Statistics in Medicine 4, 213--226.
    """
    table, sizes = _test_table(x, null_value, alternative, method, tsmethod)
    counts = table[:, 0]
    estimate = _ratio(counts[0], sizes[0], counts[1], sizes[1])
    return _score_test_result(
        counts, sizes, estimate, float(null_value), alternative, method,
        "ratio", "Risk ratio", tsmethod,
    )


def or_2x2_test(x, *, null_value=1.0, alternative="two.sided",
                method="score", tsmethod="central"):
    """Test an odds ratio in two independent samples.

    Parameters
    ----------
    x : array_like, shape (2, 2)
        Rows are samples; columns contain events and non-events.
    null_value : positive float, default 1.0
        Odds ratio under the null hypothesis.
    alternative : {"two.sided", "less", "greater"}, default "two.sided"
        Direction for the first-row odds divided by the second-row odds.
    method : {"score", "exact"}, default "score"
        Use an asymptotic score test or unconditional score-tail enumeration.
    tsmethod : {"central", "square"}, default "central"
        Two-sided ordering for the exact test.

    Returns
    -------
    TestResult
        Test statistic, p-value, sample odds ratio, and null value.

    Notes
    -----
    Exact inference enumerates the product-binomial sample space and
    evaluates inclusive score tails on a 100-point grid over the nuisance
    risk under the null. Central two-sided inference doubles the smaller of
    the separately maximized tails; ties contribute to both tails.
    Enumeration is limited to one million possible tables. The squared-score
    ordering interval in ``or_2x2_ci`` is not labeled an Agresti--Min interval.

    References
    ----------
    Agresti and Min (2002), Biostatistics 3, 379--386.
    """
    table, sizes = _test_table(x, null_value, alternative, method, tsmethod)
    a, b = (int(value) for value in table[0])
    c, d = (int(value) for value in table[1])
    numerator, denominator = a * d, b * c
    estimate = (numerator / denominator if denominator else
                (math.nan if numerator == 0 else math.inf))
    return _score_test_result(
        table[:, 0], sizes, estimate, float(null_value), alternative, method,
        "odds_ratio", "Odds ratio", tsmethod,
    )


def _test_table(x, null_value, alternative, method, tsmethod):
    table = _validate_table(x)
    sizes = table.sum(axis=1).astype(float)
    if np.any(sizes == 0):
        raise ValueError("Both sample sizes must be positive.")
    if (isinstance(null_value, (bool, np.bool_)) or
            not isinstance(null_value, Real) or
            not math.isfinite(float(null_value)) or float(null_value) <= 0):
        raise ValueError("null_value must be a positive finite number.")
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError("alternative must be two.sided, less, or greater.")
    if method not in ("score", "exact"):
        raise ValueError("method must be 'score' or 'exact'.")
    if tsmethod not in ("central", "square"):
        raise ValueError("tsmethod must be 'central' or 'square'.")
    if method != "exact" and tsmethod != "central":
        raise ValueError("tsmethod applies only to exact tests.")
    return table, sizes


def _score_test_result(counts, sizes, estimate, null_value, alternative,
                       method, parameter, estimate_name, tsmethod):
    statistic = float(_unconditional_score_stat(
        np.array([counts[0]]), np.array([counts[1]]), sizes,
        parameter, null_value,
    )[0])
    if method == "exact":
        p_value = _exact_unconditional_score(
            tuple(int(value) for value in counts),
            tuple(int(value) for value in sizes), parameter, null_value,
            alternative, tsmethod=tsmethod,
        )
        df = None
        label = f"Exact unconditional score test for {estimate_name.lower()}"
    else:
        p_value = _normal_pvalue(statistic, alternative)
        df = 1
        label = f"Score test for {estimate_name.lower()}"
    return TestResult(
        statistic, p_value, label, df=df, alternative=alternative,
        estimate=float(estimate), null_value=null_value,
        estimate_name=estimate_name,
    )


def _ratio(x1, n1, x2, n2):
    first, second = x1 / n1, x2 / n2
    return (first / second if second else
            (math.nan if first == 0 else math.inf))
