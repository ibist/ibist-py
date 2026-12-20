# Function reference

Function docstrings are the primary API reference. They describe arguments
and defaults, return fields, statistical methods, boundary cases, related
functions, references, and executable examples. Read them in Python with:

```python
import ibist

help(ibist.or_stratified_test)
help(ibist.prop_1s_ci)
help(ibist.data)
```

From a shell, use `python -m pydoc ibist.or_stratified_test`. These commands
describe the installed version; consult the changelog for release scope.

Docstrings follow [PEP 257][pep257] for general conventions and
[numpydoc][numpydoc] for scientific function documentation. Statistical
functions use Parameters, Returns, Raises, See Also, Notes, References,
and Examples, with Warns where relevant. Dataset helpers use the applicable
sections. The statistical content follows the corresponding R help pages.

## Statistical functions and R counterparts

Python names use underscores where R names use dots. Method names and
statistical defaults follow R; intentional differences are documented in
each function and its guide.

| Python function | R function | Guide |
| --- | --- | --- |
| `prop_1s_ci()` | `prop_1s_ci()` | [Binomial][binomial] |
| `prop_2s_ci()` | `prop_2s_ci()` | [Binomial][binomial] |
| `prop_test()` | `prop_test()` | [Binomial][binomial] |
| `prop_paired_ci()` | `prop_paired_ci()` | [Paired and exact][paired] |
| `prop_paired_test()` | `prop_paired_test()` | [Paired and exact][paired] |
| `rr_paired_test()` | `rr_paired_test()` | [Paired and exact][paired] |
| `or_2x2_ci()` | `or_2x2_ci()` | [Odds ratios][odds] |
| `or_2x2_test()` | `or_2x2_test()` | [Odds ratios][odds] |
| `or_paired_ci()` | `or_paired_ci()` | [Paired and exact][paired] |
| `or_paired_test()` | `or_paired_test()` | [Paired and exact][paired] |
| `or_stratified_ci()` | `or_stratified_ci()` | [Paired and exact][paired] |
| `or_stratified_test()` | `or_stratified_test()` | [Paired and exact][paired] |
| `or_homogeneity_test()` | `or_homogeneity_test()` | [Tables][tables] |
| `rr_2x2_ci()` | `rr_2x2_ci()` | [Risk ratios and rates][rates] |
| `rr_2x2_test()` | `rr_2x2_test()` | [Risk ratios and rates][rates] |
| `rate_1s_ci()` | `rate_1s_ci()` | [Risk ratios and rates][rates] |
| `rate_2s_ci()` | `rate_2s_ci()` | [Risk ratios and rates][rates] |
| `rate_test()` | `rate_test()` | [Risk ratios and rates][rates] |
| `indep_test()` | `indep_test()` | [Tables][tables] |
| `nominal_assoc()` | `nominal_assoc()` | [Tables][tables] |
| `ordinal_assoc()` | `ordinal_assoc()` | [Ordinal association][ordinal] |
| `assoc_test()` | `assoc_test()` | [Association tests][association] |
| `agreement_test()` | `agreement_test()` | [Agreement tests][agreement] |
| `trend_test()` | `trend_test()` | [Trend and power][design] |
| `power_p1s_test()` | `power_p1s_test()` | [Trend and power][design] |
| `power_p2s_test()` | `power_p2s_test()` | [Trend and power][design] |
| `power_r1s_test()` | `power_r1s_test()` | [Trend and power][design] |
| `power_r2s_test()` | `power_r2s_test()` | [Trend and power][design] |
| `asym_check()` | `asym_check()` | [Approximation diagnostics][asym] |
| `glm_gof()` | `glm_gof()` | [GLM goodness of fit][glm] |
| `meta()` | `meta()` | [Meta-analysis][meta] |
| `roc_curve()` | `roc_curve()` | [ROC analysis][roc] |
| `roc_auc()` | `roc_auc()` | [ROC analysis][roc] |
| `roc_auc_ci()` | `roc_auc_ci()` | [ROC analysis][roc] |
| `roc_auc_test()` | `roc_auc_test()` | [ROC analysis][roc] |
| `roc_curve_test()` | `roc_curve_test()` | [ROC analysis][roc] |

## Shared conventions

CI functions return `ConfInterval`, corresponding to R's `ibist_ci`. Omitted
`side` selects `"two.sided"`; `"lower"` and `"upper"` request one-sided
bounds. `alternative` remains a compatibility alias: `"greater"` selects
`"lower"`, and `"less"` selects `"upper"`. Conflicting values are errors.
Hypothesis tests use `alternative` to specify the alternative hypothesis.

Tests return `HypoTest`, corresponding to R's `htest`; nominal and ordinal
association return `NominalAssociation` and `OrdinalAssociation`.
`assoc_test()` returns one `HypoTest` or an ordered tuple of `HypoTest`
objects for multiple measures. Dotted fields become snake_case, such
as `p.value` to `p_value` and `conf.int` to `conf_int`. Result fields retain
full precision. Use `summary()` for display and `to_frame()` where provided
for pandas output. Function-specific Returns sections describe the fields
and any differences from R.

Power calculations return `PowerCalc`, corresponding to R's `power.htest`,
with resolved design parameters and full-precision power values.

## Datasets

`ibist.data()` lists the bundled datasets.
`ibist.data(name)` returns a pandas DataFrame with definitions and
provenance in `frame.attrs["ibist"]`. The
[dataset guide](datasets.md) explains variable labels, categories, missing
values, and the common R export workflow.

[binomial]: binomial-intervals.md
[paired]: paired-and-exact-intervals.md
[odds]: odds-ratio.md
[rates]: risk-ratios-and-rates.md
[tables]: contingency-tables.md
[ordinal]: ordinal-association.md
[association]: association-tests.md
[agreement]: agreement-tests.md
[design]: trend-and-power.md
[asym]: asym_check.md
[glm]: glm-gof.md
[meta]: meta-analysis.md
[roc]: roc-analysis.md
[pep257]: https://peps.python.org/pep-0257/
[numpydoc]: https://numpydoc.readthedocs.io/en/latest/format.html
