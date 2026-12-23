# Diagnose a series before choosing a model

Run `python -m pip install "falak-ml[diagnostics]"` for statsmodels and
Matplotlib. Run this example from the repository root. It uses the bundled
daily panel to investigate weekly and 30-day variation, then asks whether
past changes in one series help predict the other.

```python
from falak_ml.forecast import (
    decompose,
    granger,
    plot_correlations,
    plot_decomposition,
    plot_residuals,
    prepare,
    stationarity,
)

panel = prepare("examples/daily.csv", freq="D")
history, _ = panel.window(panel.next_date, 1)
levels = history.pivot(index="ds", columns="unique_id", values="y")
parts = decompose(levels["east"], [7, 30], method="mstl", robust=True)
print(parts.tail())

changes = levels.diff().dropna()
print(stationarity(changes["east"]))
print(granger(changes["east"], changes["west"], max_lag=3))

components = plot_decomposition(parts)
correlations = plot_correlations(changes["east"], changes["west"])
errors = plot_residuals(parts["residual"], bins=12)
components.savefig("components.png", dpi=150)
correlations.savefig("correlations.png", dpi=150)
errors.savefig("residuals.png", dpi=150)
```

Use `panel.window(origin, horizon)` at each historical forecast date so the
tests only see data released before that date. The smoothers use observations
on both sides of each point. Using a full-series decomposition as a predictor
for earlier rows leaks later values. Fit transformations separately inside
each training window.

## Read the components

Pass one finite vector or a regularly spaced, increasing pandas Series. Periods
count observations. A 30-day cycle has a fixed length even in February. Both
series in a pair must share the same index or both be plain vectors of equal
length. Align by release time before passing values that arrive on different
schedules.

| Method | How to reconstruct the observations | When to try it |
| --- | --- | --- |
| `additive` | trend + seasonal + residual | Stable seasonal amplitude |
| `multiplicative` | trend × seasonal × residual | Seasonal amplitude grows with a positive level |
| `stl` | trend + seasonal + residual | One seasonal pattern that evolves |
| `mstl` | trend + sum of seasonal components + residual | Multiple cycles such as daily and weekly in hourly data |

Classical decompositions extrapolate the trend at the boundaries. The
multiplicative method requires positive observations, trend and seasonal
factors. Use `robust=True` with STL or MSTL to downweight outliers. Provide
at least two cycles of the longest period and one more observation for
MSTL. This prevents the backend from discarding the longest season.

`parts["seasonal"]` combines all cycles. With MSTL, inspect a single cycle
through `parts["seasonal_7"]` or `parts["seasonal_30"]`. To keep only the
adjusted history, use `detrend(values, 7)` or `deseasonalize(values, 7)`.
These helpers accept the same options as `decompose`. They subtract the
specified component for additive methods and divide by it for multiplicative
decomposition.

## Interpret the tests

The [augmented Dickey–Fuller test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html)
has a unit-root null. The [KPSS test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html)
has a stationarity null. At a chosen significance level, rejecting only
the ADF null supports stationarity. Rejecting only the KPSS null suggests
checking for a unit root or a change in the series. If both tests reject
or neither rejects, inspect the trend and sample length before differencing.

Use `regression="c"` for a constant or `"ct"` for a constant plus linear
trend. ADF uses AIC to select the lag count up to `max_lag`. KPSS chooses its
own bandwidth. Read `p_relation` and `p_value` together. The KPSS table reports
bounds outside its tabulated range, so `> 0.1` means the exact value is unknown.

[Granger tests](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.grangercausalitytests.html)
fit nested linear regressions. Each row tests all predictor lags up to that
order against target lags alone. For `granger(east, west)`, a low p-value
suggests the past of west adds predictive information about east. It cannot
establish physical causation. Use stationary inputs and inspect residuals
for serial dependence. `p_holm` adjusts for testing multiple lag orders in
that call. Separate predictor searches need their own adjustment.

## Inspect the plots

Each plotting function returns a Matplotlib figure you can display in a
notebook or save on a headless server. Correlations include lag zero. At lag
`k`, cross-correlation compares the target at `t` to the predictor at `t-k`.
The shaded bands are pointwise reference intervals centered on zero with
default `alpha=0.05`. Inspect both ACF and PACF for lingering structure.
Use actual out-of-sample errors for model diagnostics. Decomposition residuals
in the example describe in-sample fit.

For algorithm details see the statsmodels guides to
[classical decomposition](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html),
[STL](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html)
and [MSTL](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.MSTL.html).
Users moving from [Darts statistics](https://unit8co.github.io/darts/generated_api/darts.utils.statistics.html)
can pass a released series directly to these functions.
