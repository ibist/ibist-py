# Paired tests and exact confidence intervals

These interfaces follow the R package. All default to 95% two-sided
intervals. `side="lower"` or `side="upper"` requests a one-sided bound at
the full error probability. Omitted `side` or `None` selects two-sided limits.
`alternative` remains a compatibility alias; conflicting values are errors.
Results use `ConfInterval` with scalar estimates, interval rows, and `side`
metadata. Method requests preserve order and repetitions.

## Paired data

```python
from ibist import (or_paired_ci, or_paired_test, prop_paired_ci,
                   prop_paired_test, rr_paired_test)

or_paired_ci([[51, 30], [10, 41]], method=["wald", "wilson", "blaker"])
prop_paired_ci(8, 25, 180, method=["score", "wald"], correct=True)
prop_paired_ci(3, 0, 4, method="wang", precision=0.0001)
prop_paired_ci(12, 4, 38, method="melded")
prop_paired_test(8, 25, 180)
rr_paired_test([[51, 30], [10, 41]])
or_paired_test([[51, 30], [10, 41]])
```

The three paired tests assess equality of marginal risks. The exact method
conditions on the number of discordant pairs and uses a binomial test with
success probability one half. `prop_paired_test()` reports the paired risk
difference and Fay--Lumbard interval; `or_paired_test()` reports the
conditional odds ratio among discordant pairs and its exact interval.
`rr_paired_test()` reports the marginal risk ratio and the same equality test,
without a confidence interval for that ratio.

`or_paired_ci()` estimates `b/c` from off-diagonal counts `b=x[0,1]` and
`c=x[1,0]`. Methods are `wald` (default), `wilson`, `clopper-pearson`, `midp`,
and `blaker`. Wald requires positive discordant counts; other methods allow
one zero count. With no discordant pairs, warn and return an undefined
estimate with `[0, inf]`. Concordant pairs do not affect conditional ORs.

`prop_paired_ci(b, c, n)` estimates `(b-c)/n` and requires positive `n` with
`b+c <= n`. Methods are `score` (default, Tango), `wald`, `agresti-min`,
`wang`, and `melded`. `correct=True` adds `1/n` to the Wald margin and labels
the result `wald-corrected`. `tol=1e-8` controls score roots. Boundary fits
are included in constrained likelihood calculations. Python uses tighter fits
than R's existing optimizer; R comparison tolerance is `3e-4` absolute.
Agresti--Min adjusts counts by 0.5 and total pairs by 2.

Wang uses the shared native C++ implementation with R's `precision=1e-5`,
`grid_one=30`, and `grid_two=20` defaults. Limits are rounded as in R.
Finite nuisance grids approximate the supremum and do not certify nominal
coverage. The paired state space grows quadratically; Python rejects more
than one million states. Increase grids for more nuisance search resolution.
The implementation preserves R's initial fixed-grid calculation as well.

The `melded` method follows Fay and Lumbard (2021), equations 7--10. With
`m=b+c`, it forms independent beta confidence variables
`B_L ~ Beta(b,c+1)`, `B_U ~ Beta(b+1,c)`, `T_L ~ Beta(m,n-m+1)`, and
`T_U ~ Beta(m+1,n-m)`, with boundary cases treated as point masses. The
paired difference is transformed as `Delta=T(2B-1)`. The lower endpoint is
the appropriate lower-tail quantile of this product, switching between
`T_L` and `T_U` according to `P(B_L <= 1/2)`; the upper limit follows by
swapping `b` and `c` and reflecting. Integration and root finding compute
the limits. The method agrees with the exact conditional McNemar decision at
zero; a general proof of nominal coverage remains open. For `(b,c,n)=(12,4,38)`,
the 95% interval is approximately `(-0.02015857, 0.42043567)`.

## Independent exact differences

```python
from ibist import prop_2s_ci

prop_2s_ci([9, 3], [10, 10], method=["newcombe", "chan-zhang"])
```

Chan--Zhang inverts inclusive unconditional score tails. For each candidate
difference, nuisance probabilities are maximized globally. Bounds on score
orderings enclose the outer acceptance set, including disconnected regions.
This construction uses neither a monotone p-value assumption nor a fixed
nuisance grid. `nuisance_tol=1e-10` controls ambiguous probability regions,
which are retained conservatively; `tol=1e-8` controls outward endpoint
accuracy. At most `(n1+1)*(n2+1) <= 1,000,000` tables are enumerated. Even
moderate samples can be expensive; no approximate method is substituted.
Continuity correction affects only applicable methods in a mixed request.

## Independent unconditional tests and intervals

```python
from ibist import (or_2x2_ci, or_2x2_test, prop_test, rr_2x2_ci,
                   rr_2x2_test)

prop_test([[4, 15], [2, 13]], method="exact")
rr_2x2_test([[4, 15], [2, 13]], method="exact")
or_2x2_test([[4, 15], [2, 13]], method="exact")
rr_2x2_ci([[4, 15], [2, 13]], method="unconditional",
          tsmethod="square")
or_2x2_ci([[4, 15], [2, 13]], method="unconditional",
          tsmethod="central")
or_2x2_ci([[2, 24], [1, 25]], method="agresti-min")
```

`prop_test()` handles a one-sample binomial test and a two-sample equality
test. Its exact one-sample method is binomial; for two samples it enumerates
the product-binomial sample space. `rr_2x2_test()` and `or_2x2_test()` test a
specified ratio using score or exact unconditional score inference. Their
matching interval functions expose the same central or squared-score
ordering through `method="unconditional"`. These methods do not condition
on the combined event total. The nuisance probability is evaluated on a
100-point grid. Enumeration is capped at one million tables. The
`chan-zhang` risk-difference interval retains its separate enclosure
algorithm; it is the central exact interval method for that estimand.

For odds ratios, `method="agresti-min"` selects the squared-score ordering,
includes ties in the `T >= T_obs` tail, and uses a 1,000-point nuisance grid.
For the paper's Table 1 (2/26 versus 1/26), it gives (0.23, 29.4) to the
published precision.

## Common odds ratios

```python
from ibist import or_stratified_ci

tables = [[[7, 3], [2, 8]], [[4, 6], [1, 9]]]
or_stratified_ci(tables, side="lower")
```

Input is a list of tables or a NumPy array of shape `(2,2,K)`. The estimate
is the conditional MLE. Exact inclusive tails of the sum of upper-left
counts give the limits. `algorithm="network"` uses log-space dynamic
programming; `"convolution"` combines direct probabilities and can underflow
in extreme tails. Deterministic strata are retained. For a singleton total
support, R's convention is estimate zero and interval `[0, inf]`; the
parameter is unidentified. Python limits the total support to one million
points. This is inference about a common OR, separate from homogeneity tests.

## Common odds-ratio tests

```python
from ibist import or_stratified_test

result = or_stratified_test(tables, common_value=1, alternative="greater")
print(result.p_value)
print(result.estimate)
```

`or_stratified_test()` mirrors R's `or_stratified_test()`. It tests a
specified positive finite null odds ratio in every stratum, default
`common_value=1`.
Alternatives are `"two.sided"` (default), `"greater"`, and `"less"`.
Conditioning fixes each table's margins. The statistic is the sum of the
observed upper-left counts, including any nonzero support minima.

One-sided p-values include the observed count. Two-sided p-values double
the smaller tail and cap the result at one, following Jung (2014). This
can differ from probability-ordered two-sided Fisher inference: for
`[[3,1],[1,8]]`, `or_stratified_test([table])` returns `74/715`, while
probability ordering returns `37/715`. One-sided single-stratum tails agree.
For non-unit `common_value`, ibist uses noncentral hypergeometric
distributions, following the R implementation. Log-space tail sums retain
probabilities near `1e-300` without subtracting a CDF from one.

The result is `HypoTest`, with `statistic`, `p_value`, `alternative`,
`null_value`, conditional common-OR `estimate`, and `n_strata`. R's
`parameter` repeats the null OR; Python stores it in `null_value`, leaving
`df=None`. Confidence limits are obtained from `or_stratified_ci()`. The test
addresses the specified null value; `or_homogeneity_test()` assesses equality
of unspecified stratum ORs. Deterministic strata are retained. With a
singleton total support, all p-values are one and R's estimate convention
is zero, although the OR is unidentified. The existing one-million-point
support limit applies.

Independent validation includes direct full-allocation enumeration,
conditional hypergeometric tails, exact null rejection probabilities,
CI/test inversion, reversal, and tiny-tail formulas. The example in
[Jung's primary paper][jung] (Table 2) gives the reported one-sided
p-value `0.1563`. An additional 456 R references check statistics, p-values,
conditional estimates, null parameters, and all alternatives. P-values use
`2e-10` relative tolerance with no absolute allowance for zero substitution;
conditional MLE comparisons allow `2e-9` relative or `1e-10` absolute error.

Jung, S.-H. (2014). Stratified Fisher's exact test and its sample size
calculation. Biometrical Journal, 56(1), 129--140.
DOI: `10.1002/bimj.201300048`.

## Native source and builds

The authoritative source and synchronization policy are in
[the R development principles][policy].
Python bundles the generated header and provenance in `src/ibist/_native/`.
From `ibist-R/`, regenerate with:

```sh
Rscript --vanilla data-raw/export-python-wang-core.R
Rscript --vanilla data-raw/export-python-wang-core.R --check
```

From `ibist-py/`, verify the copy with:

```sh
python tools/check_shared_core.py --r-source ../ibist-R
python -m pip install -e '.[dev]'
python -m pytest -q
python -m build
```

Wheels contain the compiled Python binding and are specific to their Python
version and platform. Source installations require a C++ compiler and Python
development headers. They require neither R nor Rcpp. The current publishing
workflows build Linux Python 3.12 binaries plus a source distribution; other
platforms/versions may need source compilation. CI tests Linux, macOS, and
Windows at Python 3.10, 3.12, and 3.14. Land the R core before dependent Python
CI changes. Header files are included in source distributions, as required
by [setuptools extension documentation][extensions].

## Validation and references

Checks include direct multinomial and binomial formulas, exact small-space
coverage, constrained likelihood fits, conditional hypergeometric tail and
MLE equations, analytic boundaries, and a disconnected Chan--Zhang acceptance
case. An R exporter provides 545 additional reference cases. Wang limits
match exactly at the recorded precision. Paired score fits allow `3e-4`
absolute error against R's coarser optimizer; other reference limits use
`2e-7` relative or `2e-8` absolute tolerance.

References follow the R manuals: Tango (1998), Statistics in Medicine 17,
891--908; Agresti and Min (2005), Statistics in Medicine 24, 729--740; Wang
(2012), Statistics & Probability Letters 82, 1623--1628; Fagerland, Lydersen
and Laake (2014), Statistics in Medicine 33, 2850--2875; Blaker (2000),
Canadian Journal of Statistics 28, 783--798; Chan and Zhang (1999), Biometrics
55, 1202--1209; Mehta, Patel and Gray (1985), JASA 80, 969--973. These methods
have distinct sampling assumptions and interval constructions.

[policy]:
  https://github.com/ibist/ibist-R/blob/main/CROSS_LANGUAGE_DEVELOPMENT.md
[extensions]:
  https://setuptools.pypa.io/en/latest/userguide/ext_modules.html

[jung]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3884832/
