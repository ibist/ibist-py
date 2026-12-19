"""Numerical engine for unconditional score tests of two binomial risks."""

import math

import numpy as np
from scipy.stats import binom


_TABLE_LIMIT = 1_000_000


def _exact_unconditional_score(x, n, parameter, null_value, alternative,
                               tsmethod="central", tol=1e-8):
    n1, n2 = (int(value) for value in n)
    if (n1 + 1) * (n2 + 1) > _TABLE_LIMIT:
        raise ValueError("Exact unconditional enumeration requires at most "
                         "1,000,000 possible tables.")
    x1 = np.repeat(np.arange(n1 + 1), n2 + 1)
    x2 = np.tile(np.arange(n2 + 1), n1 + 1)
    score = _unconditional_score_stat(x1, x2, n, parameter, null_value)
    observed = float(_unconditional_score_stat(
        np.array([x[0]]), np.array([x[1]]), n, parameter, null_value
    )[0])

    informative = np.ones(x1.shape, dtype=bool)
    if parameter in {"ratio", "odds_ratio"}:
        informative = ~((x1 == 0) & (x2 == 0))
    if parameter == "odds_ratio":
        informative &= ~((x1 == n1) & (x2 == n2))
    if alternative == "greater":
        return _unconditional_tail_max(
            x1, x2, (score >= observed) & informative, n, parameter,
            null_value, tol)
    if alternative == "less":
        return _unconditional_tail_max(
            x1, x2, (score <= observed) & informative,
            n, parameter,
            null_value, tol)
    if tsmethod == "square":
        return _unconditional_tail_max(
            x1, x2, (score**2 >= observed**2) & informative,
            n, parameter,
            null_value, tol)
    upper_tail = _unconditional_tail_max(
        x1, x2, (score >= observed) & informative,
        n, parameter, null_value, tol
    )
    lower_tail = _unconditional_tail_max(
        x1, x2, (score <= observed) & informative,
        n, parameter, null_value, tol
    )
    return min(1.0, 2 * min(upper_tail, lower_tail))


def _unconditional_score_ci(x, n, parameter, conf_level, alternative,
                            tsmethod="central", tol=1e-6):
    alpha = 1 - conf_level
    grid = (np.linspace(-1, 1, 101) if parameter == "difference" else
            np.exp(np.linspace(-24, 24, 101)))
    values = np.array([
        _exact_unconditional_score(
            x, n, parameter, float(value), alternative, tsmethod, tol
        ) for value in grid
    ])
    accepted = np.flatnonzero(values >= alpha)
    if not accepted.size:
        return math.nan, math.nan
    first, last = int(accepted[0]), int(accepted[-1])
    lower, upper = ((-1.0, 1.0) if parameter == "difference" else
                    (0.0, math.inf))
    if alternative != "less" and first > 0:
        lower = _ci_boundary(
            grid[first - 1], grid[first], x, n, parameter, alpha,
            alternative, tsmethod, tol, lower=True,
        )
    if alternative != "greater" and last + 1 < len(grid):
        upper = _ci_boundary(
            grid[last], grid[last + 1], x, n, parameter, alpha,
            alternative, tsmethod, tol, lower=False,
        )
    return float(lower), float(upper)


def _ci_boundary(left, right, x, n, parameter, alpha, alternative,
                 tsmethod, tol, lower):
    while right - left > tol * max(1.0, abs(left), abs(right)):
        middle = ((left + right) / 2 if parameter == "difference" else
                  math.exp((math.log(left) + math.log(right)) / 2))
        p_value = _exact_unconditional_score(
            x, n, parameter, middle, alternative, tsmethod, tol
        )
        if lower:
            if p_value >= alpha:
                right = middle
            else:
                left = middle
        elif p_value >= alpha:
            left = middle
        else:
            right = middle
    return right if lower else left


def _unconditional_tail_max(x1, x2, included, n, parameter, null_value, tol):
    n1, n2 = (int(value) for value in n)
    if parameter == "difference":
        lower = max(0.0, -null_value)
        upper = min(1.0, 1 - null_value)
    elif parameter == "ratio":
        lower, upper = 0.0, min(1.0, 1 / null_value)
    else:
        lower, upper = 0.0, 1.0

    def probability(q):
        if parameter == "difference":
            p1, p2 = q + null_value, q
        elif parameter == "ratio":
            p1, p2 = null_value * q, q
        else:
            p1 = null_value * q / (1 - q + null_value * q)
            p2 = q
        masses1 = binom.pmf(np.arange(n1 + 1), n1, p1)
        masses2 = binom.pmf(np.arange(n2 + 1), n2, p2)
        return float(np.sum(np.outer(masses1, masses2).ravel()[included]))

    return _maximize_probability(probability, lower, upper, tol)


def _maximize_probability(probability, lower, upper, tol):
    if lower == upper:
        return probability(lower)
    # exact2x2's default ucControl() uses nPgrid=100. Match that grid so
    # exact-method results agree with the package used for validation.
    grid = np.linspace(lower, upper, 100)
    values = np.array([probability(q) for q in grid])
    if float(values.max() - values.min()) <= tol:
        return float(min(1.0, values.max()))
    return min(1.0, float(values.max()))


def _unconditional_score_stat(x1, x2, n, parameter, null_value):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    n1, n2 = (float(value) for value in n)
    if parameter == "difference":
        lower, upper = max(0.0, -null_value), min(1.0, 1 - null_value)
        if lower == upper:
            p2 = np.full(x1.shape, lower)
        else:
            left = np.full(x1.shape, lower)
            right = np.full(x1.shape, upper)
            for _ in range(60):
                q = (left + right) / 2
                p1, p2 = q + null_value, q
                slope = (_binomial_slope(x1, n1, p1) +
                         _binomial_slope(x2, n2, p2))
                move_left = np.where(np.isnan(slope), False, slope > 0)
                left = np.where(move_left, q, left)
                right = np.where(move_left, right, q)
            p2 = (left + right) / 2
        p1 = p2 + null_value
        numerator = x1 / n1 - x2 / n2 - null_value
        variance = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
        numerator = np.round(numerator, 10)
        standard_error = np.round(np.sqrt(variance), 10)
        result = np.divide(numerator, standard_error,
                           out=np.copysign(
                               np.full_like(numerator, np.inf), numerator),
                           where=standard_error > 0)
        return np.where((numerator == 0) & (standard_error == 0), 0, result)
    elif parameter == "ratio":
        total = x1 + x2
        b = null_value * (n1 + x2) + n2 + x1
        discriminant = np.maximum(
            0, b**2 - 4 * null_value * (n1 + n2) * total)
        denominator = b + np.sqrt(discriminant)
        q = np.divide(2 * total, denominator, out=np.zeros_like(total),
                      where=denominator > 0)
        p1, p2 = null_value * q, q
        numerator = x1 / n1 - null_value * x2 / n2
        variance = (p1 * (1 - p1) / n1 +
                    null_value**2 * p2 * (1 - p2) / n2)
    else:
        total = x1 + x2
        left = np.full(x1.shape, -40.0)
        right = np.full(x1.shape, 40.0)
        log_theta = math.log(null_value)
        for _ in range(60):
            eta = (left + right) / 2
            p2 = _expit(eta)
            p1 = _expit(eta + log_theta)
            move_left = total - n1 * p1 - n2 * p2 > 0
            left = np.where(move_left, eta, left)
            right = np.where(move_left, right, eta)
        eta = (left + right) / 2
        p2, p1 = _expit(eta), _expit(eta + log_theta)
        all_zero, all_success = total == 0, total == n1 + n2
        p1 = np.where(all_zero, 0, np.where(all_success, 1, p1))
        p2 = np.where(all_zero, 0, np.where(all_success, 1, p2))
        v1, v2 = n1 * p1 * (1 - p1), n2 * p2 * (1 - p2)
        numerator = x1 - n1 * p1
        variance = np.divide(v1 * v2, v1 + v2,
                             out=np.zeros_like(v1), where=v1 + v2 > 0)
    standard_error = np.sqrt(np.maximum(variance, 0))
    result = np.divide(numerator, standard_error,
                       out=np.copysign(np.full_like(numerator, np.inf),
                                       numerator),
                       where=standard_error > 0)
    return np.where((numerator == 0) & (standard_error == 0), 0, result)


def _binomial_slope(x, n, p):
    success = np.divide(x, p, out=np.zeros_like(x),
                        where=(x > 0) & (p > 0))
    success = np.where((x > 0) & (p == 0), np.inf, success)
    failure = np.divide(n - x, 1 - p, out=np.zeros_like(x),
                        where=(x < n) & (p < 1))
    failure = np.where((x < n) & (p == 1), np.inf, failure)
    return success - failure


def _expit(x):
    return 1 / (1 + np.exp(-np.clip(x, -745, 745)))
