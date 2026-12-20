"""Common-effect and random-effects inverse-variance meta-analysis."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2, norm, t


_TAU_METHODS = ("dersimonian-laird", "hedges", "hunter-schmidt",
                "sidik-jonkman", "ml", "reml", "paule-mandel")


@dataclass(frozen=True, repr=False)
class MetaAnalysisResult:
    """Full-precision result of an inverse-variance meta-analysis.

    Attributes
    ----------
    estimate, std_error : float
        Pooled estimate and standard error.
    conf_int : tuple of float
        Lower and upper confidence limits for the pooled mean.
    statistic, p_value : float
        Normal Wald statistic and two-sided p-value for a zero pooled mean.
    model : {"common", "random"}
        Selected model.
    tau_method : str or None
        Random-effects variance estimator; None for a common-effect model.
    tau2 : float
        Estimated between-study variance, or zero for a common-effect model.
    weights : tuple of float
        Inverse-variance weights used for the pooled estimate.
    q_statistic, df, q_p_value : float, int, float
        Cochran Q statistic, degrees of freedom, and chi-square p-value.
    k : int
        Number of studies.
    i2, h2 : float
        Common-effect results use the Q-based definitions. Random-effects
        results use the selected tau-squared estimate and the typical
        variance of a common-effect estimate.
    prediction_interval : tuple of float or None
        Random-effects prediction interval, if at least three studies are
        available. Common-effect results and random-effects results with two
        studies have no prediction interval.
    yi, vi : tuple of float
        Original study estimates and sampling variances.
    conf_level : float
        Confidence level used for intervals.

    Notes
    -----
    R returns the corresponding ``ibist_meta`` list. Summary-effect
    confidence intervals use normal critical values. Prediction intervals use
    a t critical value with k - 2 degrees of freedom and standard error
    sqrt(std_error**2 + tau2).
    """

    estimate: float
    std_error: float
    conf_int: tuple[float, float]
    statistic: float
    p_value: float
    model: str
    tau_method: str | None
    tau2: float
    weights: tuple[float, ...]
    q_statistic: float
    df: int
    k: int
    q_p_value: float
    i2: float
    h2: float
    prediction_interval: tuple[float, float] | None
    yi: tuple[float, ...]
    vi: tuple[float, ...]
    conf_level: float

    def to_frame(self):
        """Return a fresh table of study estimates, variances, and weights."""
        return pd.DataFrame({"yi": self.yi, "vi": self.vi,
                             "weight": self.weights})

    def summary(self, digits=3):
        """Format a readable summary without rounding stored values."""
        if (isinstance(digits, bool) or not isinstance(digits, int)
                or digits < 0):
            raise ValueError("digits must be a non-negative integer.")
        lines = [f"Inverse-variance meta-analysis ({self.model} effects)"]
        if self.model == "random":
            lines.append(f"Tau-squared method: {self.tau_method}")
        lines.append(f"Studies: {self.k}")
        lines.extend((f"Estimate: {self.estimate:.{digits}f}",
                      f"Standard error: {self.std_error:.{digits}f}",
                      f"Z: {self.statistic:.{digits}f}; "
                      f"p-value: {self.p_value:.{max(1, digits)}g}",
                      f"{100*self.conf_level:g}% confidence interval: "
                      f"({self.conf_int[0]:.{digits}f}, "
                      f"{self.conf_int[1]:.{digits}f})"))
        if self.model == "random":
            lines.append(f"Tau-squared: {self.tau2:.{digits}f}")
            if self.prediction_interval is not None:
                lines.append(f"Prediction interval: "
                             f"({self.prediction_interval[0]:.{digits}f}, "
                             f"{self.prediction_interval[1]:.{digits}f})")
        lines.append(f"Q({self.df}) = {self.q_statistic:.{digits}f}; "
                     f"p-value = {self.q_p_value:.{max(1, digits)}g}")
        lines.append(f"I-squared = {self.i2:.{digits}f}%; "
                     f"H-squared = {self.h2:.{digits}f}")
        return "\n".join(lines)

    def __str__(self):
        return self.summary()

    def __repr__(self):
        return self.summary()


def meta(yi, vi, *, model="random", tau_method="reml",
               conf_level=0.95):
    """Fit a common-effect or random-effects inverse-variance meta-analysis.

    Parameters
    ----------
    yi : array_like
        One finite study effect estimate per independent study.
    vi : array_like
        Corresponding finite, strictly positive sampling variances.
    model : {"random", "common"}, default "random"
        Model for the study effects. The common-effect estimate uses weights
        1 / vi. Random-effects weights are 1 / (vi + tau2).
    tau_method : {"reml", "dersimonian-laird", "hedges", "hunter-schmidt",
                  "sidik-jonkman", "ml", "paule-mandel"}, default "reml"
        Between-study variance estimator for the random-effects model.
    conf_level : float, default 0.95
        Confidence level strictly between zero and one.

    Returns
    -------
    MetaAnalysisResult
        Pooled estimate and interval, normal Wald test, tau-squared estimate,
        study weights, Cochran Q, its p-value, I-squared, H-squared, and a
        random-effects prediction interval when at least three studies exist.
        ``to_frame()`` returns a fresh per-study table.

    Raises
    ------
    ValueError
        If the inputs are not equal-length one-dimensional finite numeric
        vectors with at least two studies and positive sampling variances, or
        if a model, estimator, or confidence level is invalid.

    Notes
    -----
    The model assumes independent normally distributed study estimates with
    known sampling variances. Cochran's Q uses common-effect weights.
    For a common-effect model, I-squared is max(0, (Q - (k - 1)) / Q) * 100,
    with zero when Q is zero, and H-squared is Q / (k - 1). For a
    random-effects model, let C = sum(a_i) - sum(a_i**2) / sum(a_i) and
    v_typical = (k - 1) / C. Then I-squared is 100 * tau2 / (v_typical +
    tau2), and H-squared is 1 + tau2 / v_typical. For DerSimonian-Laird,
    these equal the Q-based common-effect definitions. Summary-effect
    intervals use normal critical values. A random-effects prediction interval
    uses a t critical value with
    k - 2 degrees of freedom and standard error sqrt(SE**2 + tau2); it is
    omitted for fewer than three studies.

    Let a_i = 1 / vi, mu0 = sum(a_i * yi) / sum(a_i), Q =
    sum(a_i * (yi - mu0)**2), and C = sum(a_i) - sum(a_i**2) / sum(a_i).
    DerSimonian-Laird is max(0, (Q - k + 1) / C). Hedges is
    max(0, (sum((yi - mean(yi))**2) - sum(vi) + mean(vi)) / (k - 1)).
    Hunter-Schmidt is max(0, (Q - k) / sum(a_i)).

    For Sidik-Jonkman, tau0 = sum((yi - mean(yi))**2) / k, b_i =
    1 / (vi + tau0), mu_tau0 = sum(b_i * yi) / sum(b_i), and tau2 =
    tau0 * sum(b_i * (yi - mu_tau0)**2) / (k - 1). ML solves
    sum(w_i**2 * (yi - mu)**2) = sum(w_i). REML solves
    sum(w_i**2 * (yi - mu)**2) = sum(w_i) - sum(w_i**2) / sum(w_i),
    where w_i = 1 / (vi + tau2) and mu is the corresponding weighted mean.
    Paule-Mandel solves Q(tau2) = k - 1. Negative closed-form estimates are
    truncated to zero; ML, REML, and Paule-Mandel return zero when their
    estimating equations have no positive solution.

    The R interface is ``meta(yi, vi, model=..., tau_method=...)`` and
    returns an ``ibist_meta`` list with matching model and method labels.

    References
    ----------
    DerSimonian, R., and Laird, N. (1986). Meta-analysis in clinical trials.
    *Controlled Clinical Trials*, 7, 177-188.

    Hedges, L. V. (1983). A random effects model for effect sizes.
    *Psychological Bulletin*, 93, 388-395.

    Hunter, J. E., and Schmidt, F. L. (1990). *Methods of Meta-Analysis*.
    Sage.

    Sidik, K., and Jonkman, J. N. (2005). Simple heterogeneity variance
    estimation for meta-analysis. *Journal of the Royal Statistical Society:
    Series C*, 54, 367-384.

    Hardy, R. J., and Thompson, S. G. (1996). A likelihood approach to
    meta-analysis with random effects. *Statistics in Medicine*, 15, 619-629.

    Viechtbauer, W. (2005). Bias and efficiency of meta-analytic variance
    estimators in the random-effects model. *Journal of Educational and
    Behavioral Statistics*, 30, 261-293.

    Paule, R. C., and Mandel, J. (1982). Consensus values and weighting
    factors. *Journal of Research of the National Bureau of Standards*, 87,
    377-385.

    Higgins, J. P. T., Thompson, S. G., and Spiegelhalter, D. J. (2009). A
    re-evaluation of random-effects meta-analysis. *Journal of the Royal
    Statistical Society: Series A*, 172, 137-159.

    Examples
    --------
    >>> from ibist import meta
    >>> result = meta([0.18, 0.41, 0.26, 0.52, 0.33],
    ...                     [0.04, 0.09, 0.05, 0.12, 0.06],
    ...                     tau_method="paule-mandel")
    >>> round(result.estimate, 3)
    0.297
    """
    y = _study_vector(yi, "yi")
    v = _study_vector(vi, "vi")
    if len(y) != len(v):
        raise ValueError("yi and vi must have the same length.")
    if len(y) < 2:
        raise ValueError("At least two studies are required.")
    if np.any(v <= 0):
        raise ValueError("vi must contain strictly positive variances.")
    if not isinstance(model, str) or model not in ("random", "common"):
        raise ValueError("model must be 'random' or 'common'.")
    if not isinstance(tau_method, str) or tau_method not in _TAU_METHODS:
        raise ValueError("tau_method must be one of "
                         + ", ".join(repr(value) for value in _TAU_METHODS)
                         + ".")
    if (isinstance(conf_level, (bool, np.bool_))
            or not isinstance(conf_level, Real)
            or not np.isfinite(conf_level)
            or not 0 < conf_level < 1):
        raise ValueError("conf_level must be a number between 0 and 1.")
    y = np.asarray(y, dtype=float)
    v = np.asarray(v, dtype=float)
    k = len(y)
    fixed_weights = 1.0 / v
    fixed_mean = float(np.dot(fixed_weights, y) / fixed_weights.sum())
    q = float(np.dot(fixed_weights, (y - fixed_mean) ** 2))
    df = k - 1
    q_p = float(chi2.sf(q, df))
    if model == "common":
        tau2 = 0.0
        weights = fixed_weights
        estimate = fixed_mean
        chosen_method = None
        i2 = float(max(0.0, (q - df) / q) * 100) if q > 0 else 0.0
        h2 = q / df
    else:
        tau2 = _estimate_tau2(y, v, tau_method, q, fixed_weights)
        weights = 1.0 / (v + tau2)
        estimate = float(np.dot(weights, y) / weights.sum())
        chosen_method = tau_method
        coefficient = (fixed_weights.sum()
                       - np.dot(fixed_weights, fixed_weights)
                       / fixed_weights.sum())
        typical_variance = df / coefficient
        i2 = 100.0 * tau2 / (typical_variance + tau2)
        h2 = 1.0 + tau2 / typical_variance
    std_error = float(np.sqrt(1.0 / weights.sum()))
    critical = float(norm.ppf((1.0 + conf_level) / 2.0))
    conf_int = (estimate - critical * std_error,
                estimate + critical * std_error)
    statistic = estimate / std_error
    p_value = float(2.0 * norm.sf(abs(statistic)))
    prediction_interval = None
    if model == "random" and k >= 3:
        critical_t = float(t.ppf((1.0 + conf_level) / 2.0, k - 2))
        prediction_se = float(np.sqrt(std_error**2 + tau2))
        prediction_interval = (estimate - critical_t * prediction_se,
                               estimate + critical_t * prediction_se)
    return MetaAnalysisResult(
        estimate=float(estimate), std_error=std_error,
        conf_int=tuple(float(value) for value in conf_int),
        statistic=float(statistic), p_value=p_value, model=model,
        tau_method=chosen_method, tau2=float(tau2),
        weights=tuple(float(value) for value in weights), q_statistic=q,
        df=df, k=k, q_p_value=q_p, i2=i2, h2=float(h2),
        prediction_interval=(None if prediction_interval is None else
                             tuple(float(value)
                                   for value in prediction_interval)),
        yi=tuple(float(value) for value in y),
        vi=tuple(float(value) for value in v), conf_level=float(conf_level)
    )


def _study_vector(values, name):
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a one-dimensional numeric vector."
        ) from None
    if (array.ndim != 1 or array.dtype.kind not in "iuf"
            or array.dtype.kind == "b" or not np.all(np.isfinite(array))):
        raise ValueError(
            f"{name} must be a one-dimensional finite numeric vector."
        )
    return array.astype(float, copy=False)


def _estimate_tau2(y, v, method, q, fixed_weights):
    k = len(y)
    df = k - 1
    if method == "dersimonian-laird":
        denominator = fixed_weights.sum() - (
            np.dot(fixed_weights, fixed_weights) / fixed_weights.sum()
        )
        return max(0.0, (q - df) / denominator)
    if method == "hedges":
        return max(0.0, (np.sum((y - y.mean()) ** 2) - np.sum(v) + v.mean())
                   / df)
    if method == "hunter-schmidt":
        return max(0.0, (q - k) / fixed_weights.sum())
    if method == "sidik-jonkman":
        tau0 = float(np.sum((y - y.mean()) ** 2) / k)
        if tau0 == 0:
            return 0.0
        weights = 1.0 / (v + tau0)
        mean = float(np.dot(weights, y) / weights.sum())
        return tau0 * float(np.dot(weights, (y - mean) ** 2)) / df
    if method == "paule-mandel":
        def q_at(tau2):
            weights = 1.0 / (v + tau2)
            mean = np.dot(weights, y) / weights.sum()
            return float(np.dot(weights, (y - mean) ** 2))

        if q_at(0.0) <= df:
            return 0.0
        upper = max(float(np.var(y)), float(np.max(v)), np.finfo(float).tiny)
        while q_at(upper) > df:
            upper *= 2.0
        return float(brentq(lambda value: q_at(value) - df, 0.0, upper,
                            xtol=1e-12))
    if method in ("ml", "reml"):
        def score(tau2):
            weights = 1.0 / (v + tau2)
            mean = np.dot(weights, y) / weights.sum()
            residuals = y - mean
            value = np.sum(weights**2 * residuals**2) - weights.sum()
            if method == "reml":
                value += np.dot(weights, weights) / weights.sum()
            return float(value)

        if score(0.0) <= 0:
            return 0.0
        upper = max(float(np.var(y)), float(np.max(v)), np.finfo(float).tiny)
        while score(upper) > 0:
            upper *= 2.0
        return float(brentq(score, 0.0, upper, xtol=1e-12))
    raise AssertionError("validated tau_method was not handled")
