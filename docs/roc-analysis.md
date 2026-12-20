# ROC analysis

The ROC API separates curve construction, area summaries, confidence
intervals, area comparison, and curve-shape comparison. R uses the same
function and argument names.

```python
from ibist import (roc_auc, roc_auc_ci, roc_auc_test, roc_curve,
                   roc_curve_test)

response = [1, 1, 0, 0]
first = roc_curve(response, [3, 1, 2, 0], event=1)
second = roc_curve(response, [2, 0, 3, 1], event=1)
print(first.auc)
print(roc_auc(first, fpr_lim=(0, 0.1), tpr_lim=(0.8, 1)))
print(roc_auc_ci(first))
print(roc_auc_test(first, second, paired=True))
print(roc_curve_test(first, second, paired=True, statistic="ks", seed=10))
```

## Curve construction

`roc_curve(response, predictor, event, direction="auto")` requires exactly
two observed response classes. `event` identifies cases; the other value
identifies controls. Missing response/predictor pairs are removed, but
infinite predictor values are rejected. `direction` may be `"higher"` or
`"lower"`; `"auto"` compares the case and control medians.

The returned `ROCCurve` contains the original retained vectors, original row
indices, thresholds, FPR and TPR coordinates, sample counts, direction, and
full AUC. Its coordinates use linear interpolation between empirical points,
so trapezoidal AUC equals the case-control concordance estimate with half
credit for ties.

## Area in a region

`roc_auc(roc, fpr_lim=(0, 1), tpr_lim=(0, 1))` computes the area under the
piecewise-linear ROC curve inside the specified rectangle. The area below the
lower TPR limit is excluded; area above the upper TPR limit is capped. Thus
the full-range defaults give AUC, and supplying one or both bounds gives a
restricted area. Bounds must be increasing pairs within `[0, 1]`.

## Area confidence intervals

`roc_auc_ci()` returns an interval for one full or restricted ROC area.
`method="delong"` is available for full AUC and uses the empirical
case/control placement variance. `method="bootstrap"` resamples cases and
controls separately and uses percentile limits; it also supports restricted
areas. Multiple methods can be requested in an ordered sequence. Set
`n_resamples` and `seed` for bootstrap intervals.

## Area comparison

`roc_auc_test()` tests the difference `area(roc1) - area(roc2)`. `paired`
must match the study design; paired curves must retain the same response and
original row indices.

| `method` | Supported target | Inference |
| --- | --- | --- |
| `"delong"` | Full AUC only | DeLong placement variance; normal reference if paired, Welch t reference if unpaired |
| `"bootstrap"` | Full or restricted area | Case-control stratified percentile interval and centered bootstrap test |

Set `n_resamples` and `seed` for reproducible bootstrap inference. The
alternative is `"two.sided"`, `"less"`, or `"greater"`. Restricted areas
cannot use the DeLong method in this implementation.

## Curve-shape comparison

`roc_curve_test()` tests equality of curve shape, not area. It uses a centered
stratified bootstrap, following the general hypothesis-testing bootstrap
framework of Martínez-Camblor and Corral (2012). Paired resampling samples
cases and controls separately
while keeping both marker values for each sampled subject together. For
independent samples, each curve is resampled separately within cases and
controls. Bootstrap difference curves are centered by the observed difference
curve before calculating their null distances; the method does not require
exchangeability of marker labels.

The `statistic` argument selects `"ks"` (maximum vertical distance), `"l1"`
(integrated absolute distance), or `"l2"` (integrated squared distance).
Both curves are clipped to `tpr_lim` and compared over `fpr_lim`. Integration
uses a 1001-point grid. `n_resamples` must be at least 99; `seed` makes the
bootstrap sequence reproducible.

## Results

Both test functions return the existing `HypoTest` class. For an area test,
`estimate` is the area difference and `estimates` also records each area.
Curve-shape results record the distance estimate and paired status. R returns
`htest` objects for both tests. The Python curve object is `ROCCurve`; R uses
the S3 class `ibist_roc`.

## References

DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the
areas under two or more correlated receiver operating characteristic curves:
a nonparametric approach. *Biometrics*, 44, 837–845.

Martínez-Camblor, P., Carleos, C., and Corral, N. (2013). General
nonparametric ROC curve comparison. *Journal of the Korean Statistical
Society*, 42, 71–81. <https://doi.org/10.1016/j.jkss.2012.05.002>

Martínez-Camblor, P., and Corral, N. (2012). A general bootstrap algorithm for
hypothesis testing. *Journal of Statistical Planning and Inference*, 142,
589–600. <https://doi.org/10.1016/j.jspi.2011.09.003>
