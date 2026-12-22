# Compare forecast losses at each lead

Does a weekly forecast beat the last observation one day ahead? Does the
advantage persist three days out? Use `paired_losses` to trace the differences
over time and `compare_losses` to estimate a mean gap at each lead. A negative
gap favors the candidate. The gap has the same units as the loss.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(12)
days = pd.date_range("2025-01-01", periods=180)
sales = pd.DataFrame({
    "ds": days,
    "y": 50 + 8 * (days.day_of_week >= 5) + rng.normal(0, 3, len(days)),
})
history = forecast.backtest(
    sales,
    {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)},
    horizon=3, windows=90, step=1,
)
pairs = forecast.paired_losses(history, reference="last")
print(pairs.nlargest(3, "gap")[["origin", "ds", "horizon", "gap"]])
report = forecast.compare_losses(history, reference="last")
print(report[["horizon", "gap", "lower", "upper", "p_holm"]])
assert report["overlap"].tolist() == [0, 1, 2]
assert report["n_origins"].tolist() == [90, 90, 90]
```

Use the same models, issue schedule, target dates and series for all pairs.
The functions check that the actuals and their publication times agree.
The `reference` argument names the benchmark model. The `reference` column
used by direction metrics holds each series' last published observation.

| Forecast rows | Supported loss names |
| --- | --- |
| Points | `mae`, `mse`, `smape`, `direction` (three-way miss rate) |
| Quantiles | `pinball` (mean over a common grid), `wis` |
| Samples | `crps`, `brier` (direction probabilities), `wis` |

## Compare uncertainty forecasts

A wide interval can cover almost every outcome. The weighted interval score
(WIS) charges for width and for missed outcomes. The three columns below show
where each model loses points. Continue with the same sales data.

```python
draws = forecast.probabilistic(
    sales,
    {
        "all_days": forecast.npts_samples(num_samples=100, seed=7),
        "same_day": forecast.npts_samples(period=7, num_samples=100, seed=7),
    },
    horizon=3, windows=90, step=1,
)
levels = (0.5, 0.8, 0.9)
scores = forecast.interval_scores(draws, levels=levels)
parts = ["dispersion", "overprediction", "underprediction"]
np.testing.assert_allclose(scores[parts].sum(axis=1), scores["wis"])
print(scores.groupby("model")[parts + ["wis"]].mean())
tests = forecast.compare_losses(
    draws, reference="all_days", metric="wis", levels=levels,
    as_of="2025-06-20",
)
print(tests[["model", "horizon", "n_origins", "gap", "p_holm"]])
assert (tests["n_origins"] < 90).all()
```

For each central interval with coverage `c`, the width contributes
`(1 - c) / 2` times its length. An actual below the lower limit adds its
distance from that limit to overprediction. An actual above the upper limit
adds its excess to underprediction. Include half the median's absolute error
on its corresponding side. Divide each component by the number of intervals
plus one half. Their sum equals twice the mean pinball loss over the median
and all selected endpoints. See [Bracher et al. (2021)](https://doi.org/10.1371/journal.pcbi.1008618).

Supply the median and both endpoints of every requested interval for
quantile models. Samples use linearly interpolated empirical quantiles.
The default level is 80%. Use the same target units across series or a
scale-free loss if the magnitudes are hard to compare.

## What the comparison can tell you

- At each lead, the functions average paired differences across series
  within each origin. This keeps common shocks together. Duplicating a panel
  with new IDs gives the same standard error.
- With `as_of`, scoring stops before the first origin with any outcome
  published at or after the cutoff, even if later dates have arrived. This
  keeps the compared time series contiguous across all leads. Without
  `as_of`, every outcome must be present.
- The [Diebold–Mariano test](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf)
  is two-sided. By default its standard error comes from
  [cosine transforms](https://doi.org/10.1080/07350015.2018.1506926) of the
  gaps, compared with Student t values. In simulations with 8 to 80
  origins, equally good models differed at the 5% level 4% to 7% of the time.
- Set `max_lag` for a
  [Newey–West covariance with Bartlett weights](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html)
  and normal values, as in the original test. It counts successive issue
  times and must cover the later origins at or before a forecast's target
  date. Use it with hundreds of origins. In the same simulations it raised
  6% to 37% false alarms.
- Provide a regular issue schedule and weakly stationary loss differences.
  Serial dependence can last longer than either estimate allows for. Check
  stability over time with `paired_losses`. The minimum of eight origins,
  or twice the overlap plus two, is only a numerical guard.
  For constant or numerically indistinguishable gaps the descriptive gap
  remains available, with `status="constant"` and undefined test results.
- `lower` and `upper` are pointwise confidence limits for the **mean gap**.
  `p_holm` adjusts p-values across all candidate and lead pairs in a single
  call. It counts constant pairs in the family size. Decide on the metric,
  models and leads in advance and reserve a fresh evaluation period after
  model selection. Check whether the difference matters in target units.
