"""Empirical receiver operating characteristic curves and area summaries."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from .contingency import HypoTest
from .results import ConfInterval, _Interval, _ci_orientation


@dataclass(frozen=True)
class ROCCurve:
    """Empirical ROC curve with retained observations for later comparisons."""

    response: np.ndarray
    predictor: np.ndarray
    event: object
    direction: str
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auc: float
    n_case: int
    n_control: int
    row_index: np.ndarray

    def summary(self, digits=3):
        """Format curve direction, class counts, and AUC for display."""
        return ("Empirical ROC curve\n"
                f"Direction: {self.direction}\n"
                f"Cases: {self.n_case}; controls: {self.n_control}\n"
                f"AUC: {self.auc:.{digits}f}")

    def __str__(self):
        return self.summary()

    def __repr__(self):
        return self.summary()


def roc_curve(response, predictor, event, direction="auto"):
    """Construct an empirical ROC curve.

    Parameters
    ----------
    response : array-like
        Binary response vector containing exactly two observed classes.
    predictor : array-like
        Finite numeric score for each response.
    event : scalar
        Response value identifying cases; the other value identifies controls.
    direction : {"auto", "higher", "lower"}, default="auto"
        Whether higher or lower values indicate cases. ``"auto"`` compares
        case and control medians.

    Returns
    -------
    ROCCurve
        FPR/TPR coordinates, thresholds, AUC, retained observations, and row
        indices. Missing response/score pairs are removed.

    Notes
    -----
    Trapezoidal AUC gives half credit to case-control score ties.
    """
    y = np.asarray(response)
    x = np.asarray(predictor, dtype=float)
    if y.ndim != 1 or x.ndim != 1 or y.size != x.size or y.size == 0:
        raise ValueError("response and predictor must be equal-length vectors")
    valid_y = ~np.asarray(pd.isna(y), dtype=bool)
    keep = valid_y & ~np.isnan(x)
    row_index = np.flatnonzero(keep)
    y, x = y[keep], x[keep]
    if not np.all(np.isfinite(x)):
        raise ValueError("predictor values must be finite")
    classes = np.unique(y)
    if classes.size != 2 or not np.any(y == event):
        raise ValueError("response must have exactly two classes, including event")
    if direction not in ("auto", "higher", "lower"):
        raise ValueError("direction must be 'auto', 'higher', or 'lower'")
    case = y == event
    cases, controls = x[case], x[~case]
    if direction == "auto":
        direction = "higher" if np.median(cases) >= np.median(controls) else "lower"
    score = x if direction == "higher" else -x
    score_levels = np.unique(score)[::-1]
    case_groups = np.searchsorted(-score_levels, -score[case])
    control_groups = np.searchsorted(-score_levels, -score[~case])
    case_counts = np.bincount(case_groups, minlength=score_levels.size)
    control_counts = np.bincount(control_groups, minlength=score_levels.size)
    thresholds = np.r_[np.inf, score_levels, -np.inf]
    tpr = np.r_[0.0, np.cumsum(case_counts) / case.sum(), 1.0]
    fpr = np.r_[0.0, np.cumsum(control_counts) / (~case).sum(), 1.0]
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))
    raw_thresholds = thresholds if direction == "higher" else -thresholds
    return ROCCurve(y, x, event, direction, fpr, tpr, raw_thresholds, auc,
                    int(case.sum()), int((~case).sum()), row_index)


def roc_auc(roc, *, fpr_lim=(0.0, 1.0), tpr_lim=(0.0, 1.0)):
    """Compute area inside an FPR/TPR rectangle.

    Parameters
    ----------
    roc : ROCCurve
        Curve returned by :func:`roc_curve`.
    fpr_lim, tpr_lim : pair of float, default=(0, 1)
        Increasing lower and upper bounds in the unit interval. Curve area
        above the upper TPR bound is capped; area below the lower bound is
        excluded.

    Returns
    -------
    float
        Area inside the specified rectangle. Full bounds give the ordinary
        AUC.
    """
    if not isinstance(roc, ROCCurve):
        raise TypeError("roc must be an ROCCurve")
    fx = _limits(fpr_lim, "fpr_lim")
    ty = _limits(tpr_lim, "tpr_lim")
    if np.array_equal(fx, [0, 1]) and np.array_equal(ty, [0, 1]):
        return roc.auc
    area = 0.0
    for x0, x1, y0, y1 in zip(roc.fpr[:-1], roc.fpr[1:],
                              roc.tpr[:-1], roc.tpr[1:]):
        if x1 <= x0:
            continue
        left, right = max(x0, fx[0]), min(x1, fx[1])
        if right <= left:
            continue
        slope = (y1 - y0) / (x1 - x0)
        ya = y0 + slope * (left - x0)
        yb = y0 + slope * (right - x0)
        if slope == 0:
            area += (right - left) * max(0.0, min(ya, ty[1]) - ty[0])
        else:
            a = left + (ty[0] - ya) / slope
            b = left + (ty[1] - ya) / slope
            lo, hi = max(left, min(a, b)), min(right, max(a, b))
            if hi > lo:
                yl = y0 + slope * (lo - x0)
                yh = y0 + slope * (hi - x0)
                area += (hi - lo) * (yl + yh) / 2 - (hi - lo) * ty[0]
    return float(area)


def roc_auc_ci(roc, *, fpr_lim=(0.0, 1.0), tpr_lim=(0.0, 1.0),
               method="delong", n_resamples=2000, conf_level=0.95,
               side=None, alternative=None, seed=None):
    """Compute DeLong or stratified-bootstrap intervals for ROC area.

    DeLong intervals apply to full AUC. Restricted areas use stratified
    percentile bootstrap intervals. Multiple methods may be requested in an
    ordered sequence.
    """
    if not isinstance(roc, ROCCurve):
        raise TypeError("roc must be an ROCCurve")
    fx, ty = _limits(fpr_lim, "fpr_lim"), _limits(tpr_lim, "tpr_lim")
    if isinstance(method, str):
        methods = (method,)
    else:
        try:
            methods = tuple(method)
        except TypeError:
            raise ValueError("method must name delong or bootstrap") from None
    if not methods or any(name not in ("delong", "bootstrap")
                          for name in methods):
        raise ValueError("method must contain 'delong' or 'bootstrap'")
    side, alternative = _ci_orientation(side, alternative)
    if (not np.isfinite(conf_level) or not 0 < conf_level < 1):
        raise ValueError("conf_level must be strictly between zero and one")
    if seed is not None and (isinstance(seed, bool) or
                             not isinstance(seed, Integral) or seed < 0):
        raise ValueError("seed must be a non-negative integer or None")
    restricted = not np.array_equal(fx, [0, 1]) or not np.array_equal(ty, [0, 1])
    if restricted and "delong" in methods:
        raise ValueError("DeLong intervals are implemented only for full AUC")
    if "bootstrap" in methods and (
            isinstance(n_resamples, bool) or
            not isinstance(n_resamples, Integral) or n_resamples < 99):
        raise ValueError("n_resamples must be an integer of at least 99")
    if "delong" in methods and min(roc.n_case, roc.n_control) < 2:
        raise ValueError("DeLong intervals require at least two cases and "
                         "controls")

    estimate = roc_auc(roc, fpr_lim=fx, tpr_lim=ty)
    tail = (1 - conf_level) / (2 if side == "two.sided" else 1)
    intervals = []
    for name in methods:
        if name == "delong":
            case, control = _delong_influence(roc)
            se = np.sqrt(np.var(case, ddof=1) / roc.n_case +
                         np.var(control, ddof=1) / roc.n_control)
            z = norm.ppf(1 - tail)
            bounds = np.clip([estimate - z * se, estimate + z * se], 0, 1)
        else:
            boot = _auc_bootstrap_one(roc, fx, ty, n_resamples, seed)
            bounds = np.quantile(boot, [tail, 1 - tail], method="linear")
        if side == "lower":
            bounds[1] = 1.0
        elif side == "upper":
            bounds[0] = 0.0
        intervals.append(_Interval(name, float(bounds[0]), float(bounds[1])))
    return ConfInterval(estimate=float(estimate), intervals=tuple(intervals),
                        conf_level=float(conf_level), parameter="ROC area",
                        alternative=alternative)


def roc_auc_test(roc1, roc2, *, fpr_lim=(0.0, 1.0), tpr_lim=(0.0, 1.0),
                 paired=True, method="delong", n_resamples=2000,
                 conf_level=0.95, alternative="two.sided", seed=None):
    """Compare full or restricted areas under two ROC curves.

    Parameters
    ----------
    roc1, roc2 : ROCCurve
        Curves to compare. With ``paired=True``, response and retained row
        indices must agree.
    fpr_lim, tpr_lim : pair of float, default=(0, 1)
        Region bounds passed to :func:`roc_auc`.
    paired : bool, default=True
        Whether scores came from the same subjects.
    method : {"delong", "bootstrap"}, default="delong"
        DeLong inference is for full AUC; restricted areas require bootstrap.
        Paired DeLong tests use a normal reference; unpaired tests use a
        Welch t reference.
    n_resamples : int, default=2000
        Bootstrap repetitions, at least 99.
    conf_level : float, default=0.95
        Confidence level for the area-difference interval.
    alternative : {"two.sided", "less", "greater"}, default="two.sided"
        Alternative for the area difference, ``area1 - area2``.
    seed : int or None, default=None
        Seed for bootstrap resampling.

    Returns
    -------
    HypoTest
        Difference estimate, test statistic, p-value, interval, and method.
        The ``estimates`` field contains both individual areas; ``df`` is set
        for unpaired DeLong tests.

    Raises
    ------
    ValueError
        If a restricted region is requested with DeLong inference or paired
        curves do not have identical response/row alignment.
    """
    _roc_pair(roc1, roc2, paired)
    fx, ty = _limits(fpr_lim, "fpr_lim"), _limits(tpr_lim, "tpr_lim")
    if method not in {"delong", "bootstrap"}:
        raise ValueError("method must be 'delong' or 'bootstrap'")
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError("alternative must be 'two.sided', 'less', or 'greater'")
    if (not np.isfinite(conf_level) or not 0 < conf_level < 1):
        raise ValueError("conf_level must be strictly between zero and one")
    if method == "delong" and (not np.array_equal(fx, [0, 1]) or
                               not np.array_equal(ty, [0, 1])):
        raise ValueError("DeLong inference is implemented only for full AUC")
    area1, area2 = roc_auc(roc1, fpr_lim=fx, tpr_lim=ty), \
        roc_auc(roc2, fpr_lim=fx, tpr_lim=ty)
    difference = area1 - area2
    if method == "delong":
        if min(roc1.n_case, roc1.n_control, roc2.n_case,
               roc2.n_control) < 2:
            raise ValueError(
                "DeLong inference requires at least two cases and controls "
                "in each ROC curve"
            )
        variance, df = _delong_variance(roc1, roc2, paired)
        if variance < 0 or (variance == 0 and difference != 0):
            raise ValueError("estimated DeLong variance is degenerate")
        se = np.sqrt(variance)
        statistic = 0.0 if se == 0 else difference / se
        distribution = norm if df is None else student_t(df)
        if alternative == "two.sided":
            p_value = 2 * distribution.sf(abs(statistic))
            tail = (1 - conf_level) / 2
        elif alternative == "less":
            p_value, tail = distribution.cdf(statistic), 1 - conf_level
        else:
            p_value, tail = distribution.sf(statistic), 1 - conf_level
        critical = distribution.ppf(1 - tail)
        if alternative == "two.sided":
            limits = (difference - critical * se, difference + critical * se)
        elif alternative == "less":
            limits = (-np.inf, difference + critical * se)
        else:
            limits = (difference - critical * se, np.inf)
        count = None
    else:
        if (isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral)
                or n_resamples < 99):
            raise ValueError("n_resamples must be an integer of at least 99")
        boot = _auc_bootstrap(roc1, roc2, paired, fx, ty, n_resamples,
                              np.random.default_rng(seed))
        se = float(np.std(boot, ddof=1))
        centered = boot - difference
        if alternative == "two.sided":
            p_value = (1 + np.sum(np.abs(centered) >= abs(difference))) / (
                n_resamples + 1)
            tail = (1 - conf_level) / 2
        elif alternative == "less":
            p_value = (1 + np.sum(centered <= difference)) / (n_resamples + 1)
            tail = 1 - conf_level
        else:
            p_value = (1 + np.sum(centered >= difference)) / (n_resamples + 1)
            tail = 1 - conf_level
        if alternative == "two.sided":
            limits = tuple(np.quantile(boot, [tail, 1 - tail],
                                       method="weibull"))
        elif alternative == "less":
            limits = (-np.inf, float(np.quantile(boot, 1 - tail,
                                                 method="weibull")))
        else:
            limits = (float(np.quantile(boot, tail, method="weibull")),
                      np.inf)
        statistic = 0.0 if se == 0 else difference / se
        count = n_resamples
        df = None
    description = ("DeLong test for ROC areas" if method == "delong" else
                   "Stratified bootstrap test for ROC areas")
    return HypoTest(
        statistic=float(statistic), p_value=float(p_value), method=description,
        df=df, alternative=alternative, estimate=difference,
        conf_int=(float(limits[0]), float(limits[1])),
        conf_level=conf_level, null_value=0.0,
        estimate_name="Difference in ROC areas", n_resamples=count,
        estimates=(("Area 1", area1), ("Area 2", area2))
    )


def _roc_pair(roc1, roc2, paired):
    if not isinstance(roc1, ROCCurve) or not isinstance(roc2, ROCCurve):
        raise TypeError("roc1 and roc2 must be ROCCurve objects")
    if not isinstance(paired, (bool, np.bool_)):
        raise ValueError("paired must be True or False")
    if roc1.event != roc2.event:
        raise ValueError("both ROC curves must use the same event value")
    if paired and not np.array_equal(roc1.response, roc2.response):
        raise ValueError("paired ROC curves must have identical responses")
    if paired and not np.array_equal(roc1.row_index, roc2.row_index):
        raise ValueError("paired ROC curves must retain the same original rows")


def _delong_influence(roc):
    case = roc.response == roc.event
    score = roc.predictor if roc.direction == "higher" else -roc.predictor
    cases, controls = score[case], score[~case]
    sorted_controls = np.sort(controls)
    control_left = np.searchsorted(sorted_controls, cases, side="left")
    control_right = np.searchsorted(sorted_controls, cases, side="right")
    case_placement = (control_left + 0.5 *
                      (control_right - control_left)) / controls.size
    sorted_cases = np.sort(cases)
    case_left = np.searchsorted(sorted_cases, controls, side="left")
    case_right = np.searchsorted(sorted_cases, controls, side="right")
    control_placement = (cases.size - case_right + 0.5 *
                         (case_right - case_left)) / cases.size
    return case_placement, control_placement


def _delong_variance(roc1, roc2, paired):
    c1, n1 = _delong_influence(roc1)
    c2, n2 = _delong_influence(roc2)
    if paired:
        variance = (np.var(c1 - c2, ddof=1) / len(c1) +
                    np.var(n1 - n2, ddof=1) / len(n1))
        return float(variance), None
    components = np.array([np.var(c1, ddof=1) / len(c1),
                           np.var(n1, ddof=1) / len(n1),
                           np.var(c2, ddof=1) / len(c2),
                           np.var(n2, ddof=1) / len(n2)])
    variance1, variance2 = components[:2].sum(), components[2:].sum()
    total = variance1 + variance2
    df = (np.inf if total == 0 else total**2 /
          (variance1**2 / (roc1.n_case + roc1.n_control - 1) +
           variance2**2 / (roc2.n_case + roc2.n_control - 1)))
    return float(total), float(df)


def _auc_bootstrap(roc1, roc2, paired, fpr_lim, tpr_lim, n_resamples, rng):
    case1, control1 = (roc1.response == roc1.event), (roc1.response != roc1.event)
    case2, control2 = (roc2.response == roc2.event), (roc2.response != roc2.event)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        if paired:
            ci = rng.choice(np.flatnonzero(case1), case1.sum(), replace=True)
            ni = rng.choice(np.flatnonzero(control1), control1.sum(), replace=True)
            ids1 = ids2 = np.r_[ci, ni]
        else:
            ids1 = np.r_[rng.choice(np.flatnonzero(case1), case1.sum(), True),
                         rng.choice(np.flatnonzero(control1), control1.sum(), True)]
            ids2 = np.r_[rng.choice(np.flatnonzero(case2), case2.sum(), True),
                         rng.choice(np.flatnonzero(control2), control2.sum(), True)]
        y1, y2 = roc1.response[ids1], roc2.response[ids2]
        a = roc_curve(y1, roc1.predictor[ids1], event=roc1.event,
                      direction=roc1.direction)
        b = roc_curve(y2, roc2.predictor[ids2], event=roc2.event,
                      direction=roc2.direction)
        values[i] = (roc_auc(a, fpr_lim=fpr_lim, tpr_lim=tpr_lim) -
                     roc_auc(b, fpr_lim=fpr_lim, tpr_lim=tpr_lim))
    return values


def _auc_bootstrap_one(roc, fpr_lim, tpr_lim, n_resamples, seed):
    case = roc.response == roc.event
    cases = np.flatnonzero(case)
    controls = np.flatnonzero(~case)
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        ids = np.r_[rng.choice(cases, cases.size, replace=True),
                    rng.choice(controls, controls.size, replace=True)]
        boot = roc_curve(roc.response[ids], roc.predictor[ids], roc.event,
                         direction=roc.direction)
        values[i] = roc_auc(boot, fpr_lim=fpr_lim, tpr_lim=tpr_lim)
    return values


def roc_curve_test(roc1, roc2, *, fpr_lim=(0.0, 1.0), tpr_lim=(0.0, 1.0),
                   paired=True, statistic="ks", n_resamples=999, seed=None):
    """Test ROC curve equality using a centered stratified bootstrap.

    Parameters
    ----------
    roc1, roc2 : ROCCurve
        Curves to compare. Paired curves must preserve response and row order.
    fpr_lim, tpr_lim : pair of float, default=(0, 1)
    Region limits. Both curves are clipped to the TPR limits before comparing.
    paired : bool, default=True
        Whether scores came from the same subjects.
    statistic : {"ks", "l1", "l2"}, default="ks"
        Maximum vertical distance, integrated absolute distance, or integrated
        squared distance.
    n_resamples : int, default=999
        Bootstrap repetitions, at least 99.
    seed : int or None, default=None
        Seed for bootstrap resampling.

    Returns
    -------
    HypoTest
        Distance statistic, bootstrap p-value, design, and resample count.

    Notes
    -----
    Paired resampling keeps both marker scores for each sampled subject
    together. Independent resampling samples the two ROC datasets separately.
    Each bootstrap difference curve is centered by the observed difference
    curve before its distance is computed under the null. This does not use a
    marker-label exchangeability assumption.
    """
    _roc_pair(roc1, roc2, paired)
    fx, ty = _limits(fpr_lim, "fpr_lim"), _limits(tpr_lim, "tpr_lim")
    if statistic not in {"ks", "l1", "l2"}:
        raise ValueError("statistic must be 'ks', 'l1', or 'l2'")
    if (isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral)
            or n_resamples < 99):
        raise ValueError("n_resamples must be an integer of at least 99")
    grid, observed_delta = _curve_delta(roc1, roc2, fx, ty)
    observed = _curve_distance(observed_delta, grid, statistic)
    boot = np.empty(n_resamples)
    rng = np.random.default_rng(seed)
    for i in range(n_resamples):
        a, b = _bootstrap_roc_pair(roc1, roc2, paired, rng)
        _, delta = _curve_delta(a, b, fx, ty)
        boot[i] = _curve_distance(delta - observed_delta, grid, statistic)
    p_value = (1 + np.sum(boot >= observed)) / (n_resamples + 1)
    method = f"Centered bootstrap test of ROC curve shape ({statistic})"
    return HypoTest(
        statistic=float(observed), p_value=float(p_value), method=method,
        alternative="two.sided", estimate=float(observed), null_value=0.0,
        estimate_name=f"{statistic.upper()} ROC curve distance",
        n_resamples=n_resamples, paired=bool(paired)
    )


def _curve_delta(roc1, roc2, fpr_lim, tpr_lim):
    grid = np.linspace(fpr_lim[0], fpr_lim[1], 1001)
    x1, y1 = _unique_roc_xy(roc1)
    x2, y2 = _unique_roc_xy(roc2)
    y1 = np.clip(np.interp(grid, x1, y1), *tpr_lim)
    y2 = np.clip(np.interp(grid, x2, y2), *tpr_lim)
    return grid, y1 - y2


def _curve_distance(delta, grid, statistic):
    if statistic == "ks":
        return float(np.max(np.abs(delta)))
    if statistic == "l2":
        return float(np.sum(np.diff(grid) *
                            (delta[:-1]**2 + delta[:-1] * delta[1:] +
                             delta[1:]**2) / 3))
    return float(np.sum(np.diff(grid) *
                        (np.abs(delta[:-1]) + np.abs(delta[1:])) / 2))


def _unique_roc_xy(roc):
    points = {}
    for x, y in zip(roc.fpr, roc.tpr):
        points[x] = max(points.get(x, 0.0), y)
    x = np.array(sorted(points))
    return x, np.array([points[z] for z in x])


def _bootstrap_roc_pair(roc1, roc2, paired, rng):
    case1 = roc1.response == roc1.event
    control1 = ~case1
    case2 = roc2.response == roc2.event
    control2 = ~case2
    if paired:
        cases = rng.choice(np.flatnonzero(case1), case1.sum(), replace=True)
        controls = rng.choice(np.flatnonzero(control1), control1.sum(),
                              replace=True)
        ids1 = ids2 = np.r_[cases, controls]
    else:
        ids1 = np.r_[rng.choice(np.flatnonzero(case1), case1.sum(), True),
                     rng.choice(np.flatnonzero(control1), control1.sum(), True)]
        ids2 = np.r_[rng.choice(np.flatnonzero(case2), case2.sum(), True),
                     rng.choice(np.flatnonzero(control2), control2.sum(), True)]
    return (roc_curve(roc1.response[ids1], roc1.predictor[ids1], roc1.event,
                      roc1.direction),
            roc_curve(roc2.response[ids2], roc2.predictor[ids2], roc2.event,
                      roc2.direction))


def _limits(value, name):
    limits = np.asarray(value, dtype=float)
    if (limits.shape != (2,) or not np.all(np.isfinite(limits)) or
            limits[0] < 0 or limits[1] > 1 or limits[0] >= limits[1]):
        raise ValueError(f"{name} must be two increasing values in [0, 1]")
    return limits
