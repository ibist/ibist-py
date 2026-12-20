# Inverse-variance meta-analysis

`ibist.meta()` fits a common-effect or random-effects model to independent
study estimates and their known sampling variances. Supply effect estimates
and variances directly; the function does not derive effect sizes from raw
study data.

```python
from ibist import meta

result = meta(
    [0.18, 0.41, 0.26, 0.52, 0.33],
    [0.04, 0.09, 0.05, 0.12, 0.06],
    model="random",
    tau_method="paule-mandel",
)
result.summary()
result.to_frame()
```

The common-effect model uses inverse sampling-variance weights. The
random-effects model uses inverse marginal-variance weights and accepts these
tau-squared methods: `dersimonian-laird`, `hedges`, `hunter-schmidt`,
`sidik-jonkman`, `ml`, `reml`, and `paule-mandel`. Hedges and Hunter-Schmidt
estimates are truncated to zero when negative. Sidik-Jonkman is nonnegative
by construction. Paule-Mandel solves the Q equation when the estimate is
positive. R uses the same method labels.

Results include the pooled estimate, normal Wald interval and test,
number of studies, tau-squared, study weights, Cochran Q and its p-value,
I-squared, and
H-squared. Random-effects fits with at least three studies also include a
prediction interval using a t critical value with `k - 2` degrees of freedom.
`MetaAnalysisResult` stores full-precision values; `to_frame()` returns study
estimates, variances, and weights in a new DataFrame.

The input assumes independent normally distributed study estimates with
known, positive sampling variances. Meta-regression, multilevel models, and
network models are outside this function's scope.

## References

See `help(ibist.meta)` for full references to DerSimonian-Laird, Hedges,
Hunter-Schmidt, Sidik-Jonkman, ML, REML, Paule-Mandel, and the prediction
interval construction.
