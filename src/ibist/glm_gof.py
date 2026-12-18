"""Family-specific goodness-of-fit tests for fitted statsmodels GLMs."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
import warnings

import numpy as np
import pandas as pd
from scipy.special import logit, xlogy
from scipy.stats import chi2

from .asym_check import _result
from .contingency import TestResult, _digits, _flag


@dataclass(frozen=True, repr=False)
class GLMGOFResults(Sequence):
    """Ordered TestResult collection, corresponding to ibist_glm_gof_tests.

    results retains requested order and repetitions. methods identifies the
    procedures. to_frame() returns a fresh table; p-values are unadjusted.
    """

    results: tuple[TestResult, ...]

    def __len__(self):
        return len(self.results)

    def __getitem__(self, item):
        return self.results[item]

    @property
    def methods(self):
        return tuple(result.test_method for result in self.results)

    def to_frame(self):
        """Fresh full-precision table with one row per requested method."""
        return pd.DataFrame([(r.statistic, r.df, r.p_value) for r in self],
                            index=pd.Index(self.methods, name="method"),
                            columns=("statistic", "df", "p_value"))

    def summary(self, digits=4):
        """Format a combined table without changing stored precision."""
        _digits(digits)
        return (self.to_frame().to_string(float_format=lambda x:
                                         f"{x:.{digits}g}") +
                "\nTests use the same fit; p-values are unadjusted.")

    def __str__(self):
        return self.summary()

    def __repr__(self):
        return self.summary()


def glm_gof(fit, *, method="pearson", n_groups=10, grouping="target",
            pool=False, min_n=5, min_expected=5, asym_check=False):
    """Test goodness of fit of a fitted binomial or Poisson GLM.

    Parameters
    ----------
    fit : fitted statsmodels GLM result
        Converged, unpenalized Binomial or Poisson model with dispersion one.
        Binomial endog may be binary, proportions with integer trial weights,
        or success/failure columns. Formula-based two-level categorical
        responses use the second category as the event, matching R. Numeric
        responses use 1 as the event. Frequency weights must be integer counts.
        Analytic/survey weights, constrained fits, and other families are
        unsupported. Poisson variance weights must all be one.
    method : str or sequence of str, default "pearson"
        pearson, deviance, hosmer-lemeshow, osius-rojek, or stukel. Last three
        require a Binomial logit model. Order and repetitions are retained.
    n_groups : int, default 10
        Requested Hosmer-Lemeshow groups, >=3. Probability ties stay together;
        actual groups may be fewer. Ties use 14 significant digits.
        A nondefault value requires that method.
    grouping : {"target", "quantile"}, default "target"
        Hosmer-Lemeshow grouping rule. Quantile grouping uses weighted type-7
        quantiles without expanding frequency-weighted observations.
    pool : bool, default False
        Pool adjacent covariate-pattern groups for Pearson and deviance until
        both count thresholds are met. With multiple methods, this applies
        only to Pearson and deviance.
    min_n : float, default 5
        Minimum total count for each pooled group.
    min_expected : float, default 5
        Minimum expected event count for each pooled group.
    asym_check : bool, default False
        Attach method-specific approximation diagnostics. All methods here
        are asymptotic. Adequacy is unassessed pending stabilized R checks.

    Returns
    -------
    TestResult or GLMGOFResults
        One method returns statistic, df, p_value, family, link, test_method,
        and copied groups. Multiple methods return an ordered collection.
        Diagnostics needed for post-checks are retained regardless of flag.
        Results do not retain the fitted model. P-values are unadjusted.

    Raises
    ------
    ValueError
        For unsupported fits, invalid counts/settings, boundary fitted means,
        nonconvergence, nonpositive df, or singular test standardization.

    Warns
    -----
    RuntimeWarning
        If a stated expected-count approximation criterion is not met.

    See Also
    --------
    asym_check : Standalone pre- and post-inference approximation diagnostics.

    Notes
    -----
    Matches R glm_gof(). Pearson and deviance aggregate identical design rows
    AND offsets, preserving fitted expected totals, and use J-rank df. There
    is no automatic pooling; optional pooling is controlled by ``pool``. For
    individual Poisson outcomes, aggregation checks grouped means rather than
    all aspects of individual dispersion.

    For grouped binomial data, Pearson is sum((O-E)**2 / (E*(1-E/n))) and
    deviance is 2*sum(O*log(O/E) + (n-O)*log((n-O)/(n-E))). For Poisson
    data, Pearson is sum((O-E)**2/E) and deviance is
    2*sum(O*log(O/E) - (O-E)). Here O, E, and n are observed events,
    expected events, and trials (or frequencies); df is J-rank. Optional
    pooling merges adjacent patterns in fitted-mean order until each group
    reaches min_n and min_expected.

    Hosmer-Lemeshow uses SAS's target-frequency grouping, always combining
    probability ties, with actual group count minus two df. An intercept is
    required. Quantile grouping uses type-7 quantiles of the expanded weighted
    sample without expanding its rows. Tied fitted probabilities stay whole.

    Hosmer-Lemeshow groups fitted probabilities using the SAS target-frequency
    rule. For group h, E_h and n_h are the expected events and trials; the
    statistic sums (O_h-E_h)**2/[E_h*(1-E_h/n_h)] and uses H-2 df.

    Osius-Rojek uses the SAS variant centered at J, not J-rank. For profile
    trials n_i and probabilities p_i, its variance is
    2*sum(1-1/n_i) plus the squared residual norm after projecting
    (1-2*p_i)/sqrt(n_i*p_i*(1-p_i)) onto the weighted model space. The
    returned statistic is the squared standardized statistic, on one df.

    Stukel adds z1=eta**2*I(eta>=0) and z2=eta**2*I(eta<0) in an efficient
    score test, with offsets included in eta. Nuisance projection removes
    original model terms. df is the estimable increment, one or two;
    zero increment is an error. No augmented fit is run. Column-scaled SVD
    projections use relative tolerance 1e-10. Projection noise below
    1e-10*max(original column norm, 1) is discarded; standardizing variance
    <=1e-12 is numerically degenerate. Diagnostics report condition_met=None
    for all methods until the R checks stabilize. Inference validation
    remains in place.

    References
    ----------
    SAS Institute. SAS/STAT User's Guide, LOGISTIC Procedure, Goodness-of-Fit
    Tests, chapter 79, pp. 6050-6053. https://support.sas.com/documentation/
    Hosmer and Lemeshow (1980). Communications in Statistics A9, 1043-1069.
    Osius and Rojek (1992). JASA 87, 1145-1152.
    Hyndman and Fan (1996). The American Statistician 50, 361-365.
    doi:10.1080/00031305.1996.10473566.
    Stukel (1988). JASA 83, 426-431.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> y = np.array([0, 0, 0, 7, 6, 17])
    >>> n = np.array([14, 20, 19, 18, 12, 17])
    >>> x = sm.add_constant(np.arange(25, 76, 10))
    >>> fit = sm.GLM(np.column_stack((y, n-y)), x,
    ...              family=sm.families.Binomial()).fit()
    >>> result = glm_gof(fit, method="osius-rojek")
    >>> result.df
    1
    """
    asym_check = _flag(asym_check, "asym_check")
    data = _data(fit)
    methods = _methods(method, n_groups, grouping, data, pool, min_n,
                       min_expected)
    results = []
    for name in methods:
        parts = _parts(data, name, n_groups, grouping=grouping,
                       pool=pool and name in ("pearson", "deviance"),
                       min_n=min_n, min_expected=min_expected)
        check = _check(data, name, parts)
        if check.condition_met is False:
            warnings.warn(name + ": approximation criterion not met; inspect "
                          "diagnostics", RuntimeWarning, stacklevel=2)
        statistic = _stat(data, name, parts)
        groups = parts["groups"]
        observed = groups[["observed"]].copy()
        expected = groups[["expected"]].copy()
        results.append(TestResult(
            statistic, float(chi2.sf(statistic, parts["df"])),
            f"GLM {name} goodness-of-fit test", df=parts["df"],
            observed=observed, expected=expected, test_method=name,
            family=data["family"], link=data["link"],
            diagnostics=check if asym_check else None, _gof_diagnostics=check))
    return results[0] if len(results) == 1 else GLMGOFResults(tuple(results))


def _basis(x):
    if not x.shape[1]:
        return np.zeros((len(x), 0))
    scale = np.sqrt(np.sum(x*x, axis=0))
    x = x[:, scale > 0]
    if not x.shape[1]:
        return np.zeros((len(x), 0))
    u, singular, _ = np.linalg.svd(x/scale[scale > 0], full_matrices=False)
    return u[:, singular > 1e-10*singular.max()]


def _data(fit):
    from statsmodels.genmod.generalized_linear_model import (
        GLMResults, GLMResultsWrapper)
    from statsmodels.genmod.families import Binomial, Poisson
    if (not isinstance(fit, (GLMResults, GLMResultsWrapper)) or
            not getattr(fit, "converged", False)):
        raise ValueError("fit must be a converged statsmodels GLM result.")
    if hasattr(fit, "constraints"):
        raise ValueError("Constrained fits are unsupported.")
    model = fit.model
    fam = model.family
    if (type(fam) not in (Binomial, Poisson) or
            not np.isclose(fit.scale, 1, rtol=1e-12, atol=0)):
        raise ValueError("Only Binomial/Poisson GLMs with dispersion one "
                         "are supported.")
    family = "binomial" if type(fam) is Binomial else "poisson"
    link = fam.link.__class__.__name__.lower()
    if model.exog is None or model.endog is None:
        raise ValueError("fit must retain its design and response.")
    x = np.asarray(model.exog, dtype=float)
    y = np.asarray(model.endog, dtype=float)
    freq = np.broadcast_to(np.asarray(model.freq_weights, float), y.shape)
    var = np.broadcast_to(np.asarray(model.var_weights, float), y.shape)
    trials = np.broadcast_to(np.asarray(model.n_trials, float), y.shape)
    if np.any(freq < 0) or np.any(np.abs(freq-np.round(freq)) > 1e-7):
        raise ValueError("Frequency weights must be integer counts.")
    if family == "poisson" and np.any(var != 1):
        raise ValueError("Poisson analytic variance weights are unsupported.")
    mu = np.asarray(fit.fittedvalues, dtype=float)
    original = getattr(model.data, "orig_endog", None)
    frame = getattr(model.data, "frame", None)
    formula = getattr(model, "formula", None)
    response_name = (formula.split("~", 1)[0].strip()
                     if isinstance(formula, str) else None)
    if (isinstance(original, pd.DataFrame) and original.shape[1] == 2 and
            isinstance(frame, pd.DataFrame) and response_name in frame and
            isinstance(frame[response_name].dtype, pd.CategoricalDtype)):
        # Patsy encodes the first category as 1 in its two-column response;
        # R treats the second level as the binomial event.
        y = 1-y
        mu = 1-mu
    offset = np.broadcast_to(np.asarray(getattr(model, "_offset_exposure", 0),
                                        dtype=float), y.shape)
    n = freq * var * trials if family == "binomial" else freq
    observed = y*n
    counts = (np.r_[n, observed, n-observed] if family == "binomial" else
              np.r_[y, n])
    active_mu = mu[n > 0]
    if (not all(np.isfinite(a).all() for a in (x, y, n, active_mu, offset)) or
            np.any(active_mu <= 0) or
            (family == "binomial" and np.any(active_mu >= 1))):
        raise ValueError("Invalid retained inputs or boundary fitted means.")
    if (np.any(counts < 0) or np.any(np.abs(counts-np.round(counts)) > 1e-7)
            or n.sum() > 2**53-1 or observed.sum() > 2**53-1):
        raise ValueError("Weights must encode integer counts/frequencies.")
    keep = n > 0
    x, offset, n, observed = x[keep], offset[keep], n[keep], observed[keep]
    expected = n*mu[keep]
    if not len(n):
        raise ValueError("No positive-weight observations.")
    index, first, ids = {}, [], []
    for i, row in enumerate(np.column_stack((x, offset))):
        key = tuple(row)
        if key not in index:
            index[key] = len(first)
            first.append(i)
        ids.append(index[key])
    groups = len(first)
    aggregate = lambda z: np.bincount(ids, weights=z, minlength=groups)
    data = dict(family=family, link=link, x=x[first], n=aggregate(n),
                observed=aggregate(observed), expected=aggregate(expected))
    data["mu"] = data["expected"]/data["n"]
    data["variance"] = (data["expected"]*(1-data["mu"])
                        if family == "binomial" else data["expected"])
    data["q"] = _basis(np.sqrt(data["variance"])[:, None]*data["x"])
    data["rank"] = data["q"].shape[1]
    return data


def _methods(method, n_groups, grouping, data, pool, min_n, min_expected):
    from .risk_ratio import _methods as choose
    methods = tuple(choose(method, ("pearson", "deviance", "hosmer-lemeshow",
                                    "osius-rojek", "stukel")))
    if (isinstance(n_groups, (bool, np.bool_)) or
            not isinstance(n_groups, Real) or not np.isfinite(n_groups) or
            n_groups < 3 or int(n_groups) != n_groups):
        raise ValueError("n_groups must be an integer >=3.")
    if n_groups != 10 and "hosmer-lemeshow" not in methods:
        raise ValueError("n_groups applies only to Hosmer-Lemeshow.")
    if not isinstance(grouping, str) or grouping not in ("target", "quantile"):
        raise ValueError("grouping must be 'target' or 'quantile'.")
    if grouping != "target" and "hosmer-lemeshow" not in methods:
        raise ValueError("grouping applies only to Hosmer-Lemeshow.")
    if not isinstance(pool, (bool, np.bool_)):
        raise ValueError("pool must be True or False.")
    if pool and not any(m in ("pearson", "deviance") for m in methods):
        raise ValueError("pool applies only to Pearson and deviance.")
    if (isinstance(min_n, (bool, np.bool_)) or not isinstance(min_n, Real) or
            not np.isfinite(min_n) or min_n <= 0):
        raise ValueError("min_n must be a positive number.")
    if (isinstance(min_expected, (bool, np.bool_)) or
            not isinstance(min_expected, Real) or
            not np.isfinite(min_expected) or min_expected < 0):
        raise ValueError("min_expected must be a non-negative number.")
    if (any(m not in ("pearson", "deviance") for m in methods) and
            (data["family"] != "binomial" or data["link"] != "logit")):
        raise ValueError("Requested method requires a Binomial logit model.")
    return methods


def _hl(data, n_groups, grouping):
    if grouping == "quantile":
        return _hl_quantile(data, n_groups)
    q = _basis(data["x"])
    if np.max(np.abs(1 - q@q.sum(axis=0))) > 1e-7:
        raise ValueError("Hosmer-Lemeshow requires an intercept.")
    order = np.argsort(data["mu"], kind="stable")
    p = np.array([float(format(value, ".14g")) for value in data["mu"][order]])
    _, ids = np.unique(p, return_inverse=True)
    blocks = np.column_stack([np.bincount(ids, weights=data[k][order])
                              for k in ("observed", "expected", "n")])
    target = np.floor(blocks[:, 2].sum()/n_groups + .5)
    group, current, size = [], 0, 0
    for i, row in enumerate(blocks):
        f = row[2]
        if (i > 0 and current < n_groups-1 and
                not (size < target and size + np.floor(f/2) <= target)):
            current += 1
            size = 0
        group.append(current)
        size += f
    group = np.asarray(group)
    if current > 0 and size < blocks[:, 2].sum()/(2*n_groups):
        group[group == current] = current-1
    values = np.column_stack([np.bincount(group, weights=blocks[:, j])
                              for j in range(3)])
    return pd.DataFrame(values, columns=("observed", "expected", "n"))


def _hl_quantile(data, n_groups):
    order = np.argsort(data["mu"], kind="stable")
    probabilities = data["mu"][order]
    cumulative = np.cumsum(data["n"][order])
    h = 1 + (data["n"].sum()-1) * np.linspace(
        0, 1, int(n_groups)+1)
    index = np.floor(h).astype(int)
    lower = np.searchsorted(cumulative, index-1, side="right")
    upper = np.searchsorted(cumulative, np.ceil(h).astype(int)-1,
                            side="right")
    breaks = probabilities[lower].copy()
    interpolate = ((h > index) & (probabilities[upper] != breaks))
    fraction = h[interpolate]-index[interpolate]
    breaks[interpolate] = ((1-fraction)*breaks[interpolate] +
                           fraction*probabilities[upper[interpolate]])
    breaks = np.unique(breaks)
    if len(breaks) < 2:
        group = np.zeros(len(data["mu"]), dtype=int)
    else:
        group = np.maximum(np.searchsorted(
            breaks, data["mu"], side="left")-1, 0)
    values = np.column_stack([
        np.bincount(group, weights=data[key], minlength=group.max()+1)
        for key in ("observed", "expected", "n")])
    return pd.DataFrame(values, columns=("observed", "expected", "n"))


def _parts(data, method, n_groups, validate=True, grouping="target",
           pool=False, min_n=5, min_expected=5):
    groups = pd.DataFrame({k: data[k] for k in ("observed", "expected", "n")})
    pooling = False
    if pool and method in ("pearson", "deviance"):
        groups = _pool(groups, min_n, min_expected)
        pooling = True
    parts = dict(groups=groups, df=len(groups)-data["rank"])
    if method == "hosmer-lemeshow":
        parts["groups"] = _hl(data, n_groups, grouping)
        parts["df"] = len(parts["groups"])-2
        parts["requested_groups"] = int(n_groups)
        parts["grouping"] = grouping
    if method in ("pearson", "deviance"):
        parts.update(pooling=pooling, min_n=min_n,
                     min_expected=min_expected)
    if method == "osius-rojek":
        v = (1-2*data["mu"])/np.sqrt(data["variance"])
        residual = v-data["q"]@(data["q"].T@v)
        parts["variance"] = float(2*np.sum(1-1/data["n"])+residual@residual)
        if validate and (not np.isfinite(parts["variance"]) or
                         parts["variance"] <= 1e-12):
            raise ValueError("Osius-Rojek variance is zero or unstable.")
        parts["df"] = 1
    if method == "stukel":
        eta = logit(data["mu"])
        z = np.column_stack((eta**2*(eta >= 0), eta**2*(eta < 0)))
        original = np.sqrt(data["variance"])[:, None]*z
        a = original-data["q"]@(data["q"].T@original)
        small = np.linalg.norm(a, axis=0) <= (
            1e-10*np.maximum(np.linalg.norm(original, axis=0), 1))
        a[:, small] = 0
        parts["q"] = _basis(a)
        parts["df"] = parts["q"].shape[1]
    if validate and parts["df"] <= 0:
        raise ValueError("No positive residual or added-term degrees of "
                         "freedom.")
    return parts


def _pool(groups, min_n, min_expected):
    ordered = groups.assign(_mean=groups.expected/groups.n).sort_values(
        "_mean", kind="stable")
    pooled = []
    observed = expected = n = 0.0
    for row in ordered.itertuples(index=False):
        observed += row.observed
        expected += row.expected
        n += row.n
        if n >= min_n and expected >= min_expected:
            pooled.append((observed, expected, n))
            observed = expected = n = 0.0
    if n > 0:
        if pooled:
            previous = pooled[-1]
            pooled[-1] = (previous[0] + observed,
                          previous[1] + expected, previous[2] + n)
        else:
            pooled.append((observed, expected, n))
    return pd.DataFrame(pooled, columns=("observed", "expected", "n"))


def _stat(data, method, parts):
    tab = parts["groups"]
    if method == "stukel":
        residual = (data["observed"]-data["expected"])/np.sqrt(data["variance"])
        return float(np.sum((parts["q"].T@residual)**2))
    o, e, n = (tab[k].to_numpy() for k in ("observed", "expected", "n"))
    variance = e*(1-e/n) if data["family"] == "binomial" else e
    pearson = float(np.sum((o-e)**2/variance))
    if method == "osius-rojek":
        return (pearson-len(tab))**2/parts["variance"]
    if method != "deviance":
        return pearson
    value = np.sum(xlogy(o, o/e))
    value += (np.sum(xlogy(n-o, (n-o)/(n-e))) if data["family"] == "binomial"
              else -np.sum(o-e))
    return max(0., float(2*value))


def _check(data, method, parts):
    tab = parts["groups"]
    rows = [(method, "asymptotic adequacy", None, None, None, None)]
    notes = ["Adequacy is unassessed pending stabilization of R checks.",
             "Computability does not establish approximation accuracy."]
    details = dict(family=data["family"], link=data["link"],
                   rank=data["rank"], converged=True, boundary_fitted=False,
                   groups=tab, minimum_fitted_margin=float(np.min(
                       np.minimum(data["mu"], 1-data["mu"])
                       if data["family"] == "binomial" else data["mu"])))
    if "pooling" in parts:
        details.update(pooling=parts["pooling"], min_n=parts["min_n"],
                       min_expected=parts["min_expected"])
    if "grouping" in parts:
        details.update(grouping=parts["grouping"],
                       requested_groups=parts["requested_groups"],
                       actual_groups=len(tab))
    if method in ("pearson", "deviance"):
        notes.append("Adjacent groups were pooled." if parts["pooling"] else
                     "Groups were not pooled.")
    return _result("GLM goodness of fit", method, True, rows, details, notes)


def _combine(checks):
    if len(checks) == 1:
        return checks[0]
    notes = tuple(dict.fromkeys(n for c in checks for n in c.notes[:-1]))
    return _result("GLM goodness of fit", tuple(c.method for c in checks), True,
                   [row for c in checks for row in c._checks],
                   dict(methods=tuple(c.details for c in checks)), notes)


def _precheck(fit, *, method="pearson", n_groups=10, grouping="target",
              pool=False, min_n=5, min_expected=5, asym_check=False):
    _flag(asym_check, "asym_check")
    data = _data(fit)
    methods = _methods(method, n_groups, grouping, data, pool, min_n,
                       min_expected)
    return _combine([_check(data, m, _parts(
        data, m, n_groups, validate=False, grouping=grouping,
        pool=pool and m in ("pearson", "deviance"), min_n=min_n,
        min_expected=min_expected)) for m in methods])
