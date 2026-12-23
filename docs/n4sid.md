# Estimate a shared state-space model from several series

Use `fit_n4sid` when measurements move together and a schedule or
other external input can affect them immediately or at later dates.
The model learns the system matrices and the joint noise covariance.
It can forecast without external inputs too.

## Forecast total rentals across two customer groups

Download the UCI Bike Sharing data to `/tmp/bike-validation.zip` using
the [daily benchmark instructions](daily-benchmark.md#reproduce-the-comparison).
For the last week of 2012, assume that the holiday calendar is known
and all earlier daily counts have arrived.

```python
from zipfile import ZipFile

import numpy as np
import pandas as pd

from falak_ml import forecast

with ZipFile("/tmp/bike-validation.zip") as archive:
    with archive.open("day.csv") as source:
        days = pd.read_csv(source, parse_dates=["dteday"])
counts = days[["casual", "registered"]].to_numpy()
holiday = days.holiday.to_numpy()
fit = forecast.fit_n4sid(counts[:-7], inputs=holiday[:-7], order=4)
means, covs = fit.predict(7, inputs=holiday[-7:])
print("Mean weekly rentals", round(means.sum()))
print("Weekly standard deviation", round(np.sqrt(fit.covariance(7).sum())))
paths = fit.sample(7, inputs=holiday[-7:], num_samples=5000, seed=19)
print("Observed weekly rentals", counts[-7:].sum())
print("90% upper limit", round(np.quantile(paths.sum(axis=(1, 2)), 0.9)))
```

The mean is 18,966 rentals with a standard deviation of 4,536.
The actual total was 12,529. Daily forecast errors and customer groups
can move together, so the variance of the total includes **all** entries
of the joint covariance matrix. To estimate a percentile, add the counts
within each path before taking the quantile. Here the simulated 90th
percentile is about 24,835.

* `predict` returns means indexed by date and series, plus one covariance
  matrix across series per date.
* `covariance` has axes date, series, date, series. Its memory cost grows
  quadratically with the number of forecast values. Use `sample` for
  long horizons if you only need the distribution of an aggregate.
* `sample` returns paths indexed by sample, date and series. Reusing the
  same seed keeps the shocks fixed when comparing input schedules.

## Evaluate weekly forecasts with delayed reports

Now assume the two counts arrive two days later and the holiday flag
is available ten days in advance. Each forecast starts with the latest
released observation, simulates the two unreported days, then scores
the next seven. Continue with `days` from the first example.

```python
rides = days.rename(columns={"dteday": "ds"}).melt(
    id_vars=["ds", "holiday"],
    value_vars=["casual", "registered"],
    var_name="unique_id",
    value_name="y",
)
rides["known_at"] = rides.ds - pd.Timedelta(10, "D")
rides["available_at"] = rides.ds + pd.Timedelta(2, "D")

draws = forecast.probabilistic(
    rides,
    {"joint": forecast.n4sid_samples(order=4, num_samples=500, seed=19)},
    known=("holiday",),
    horizon=7,
    windows=8,
    step=7,
)
assert draws.bridge.eq(2).all()
totals = draws.groupby(["origin", "sample"])[["prediction", "actual"]].sum()
scores = totals.groupby("origin").mean()
print("Weekly MAE", round((scores.prediction - scores.actual).abs().mean()))
```

The average absolute error over these eight weekly totals was about
7,523 rentals. These are weekly totals across both groups. A daily
per-group score would answer a different question.

Use `n4sid(order=4)` in `run` for point forecasts. For exact marginal
Gaussian quantiles in `probabilistic`, use
`n4sid_samples(order=4, quantiles=(0.05, 0.5, 0.95))`. Both panel factories
refit at each issue date. Quantiles alone do not describe dependence
between dates or groups.

## Fit each series on its own

`n4sid` describes all series of a table with one shared model. That suits
series that move together, like the two customer groups above. The history it
needs grows with the number of series. `run_independent` fits one model per
series instead:

```python
own = forecast.run_independent(
    "examples/daily.csv",
    {
        "as in Darts": forecast.n4sid(order=2, block_rows=10, center=False),
        "defaults": forecast.n4sid(order=2),
    },
    horizon=7,
    windows=6,
    step=7,
    ensemble=False,
    select=False,
)
print(own.leaderboard[["model", "mae"]].round(2))
```

```text
         model   mae
0  as in Darts  7.59
1     defaults  8.36
```

The first model uses the settings of Darts' `KalmanForecaster(dim_x=2)`, whose
MAE on the same 84 forecasts is 7.35. On three monthly series the two tie, with
errors of 1.875 and 1.885 times those of a seasonal baseline inside the
training data. `block_rows` must be larger than `order`, so `dim_x=12` becomes
`order=12, block_rows=13`.

Compare the choices on your own data. In this table the shared model with the
same settings does better, with an MAE of 6.83. `center=False` helped on daily
and monthly series. On eight hourly series the default was better, with 1.85
against 3.39.

## Choose the inputs and state dimension

* Use a complete regular grid with one column per series for `fit_n4sid`.
  Supply only rows observed at issue time. The array API uses positional
  alignment and takes no timestamps. Pass one row of inputs per step,
  in the training column order. Use the panel workflows above to
  enforce `available_at` and `known_at`.
* Inputs should be exogenous and known for every intervening and
  forecast date. The panel factories use a single shared input per
  feature when its entire history agrees across all series. Future
  copies must then agree too. Otherwise the feature contributes one
  input per series.
* Choose `order`, the number of latent states, using earlier validation
  windows. Inspect `fit.singular_values` for a drop in predictive strength.
  The past and future blocks each span `block_rows` steps, defaulting
  to `max(6, 2 * order)`. Their depth must exceed the order.
* With `m` series and `k` input columns, the minimum training length is
  `block_rows * (2 + m + 2 * k)`. More history usually improves estimation.
  The input lag matrix across both blocks must have full column rank.
  Constant inputs, duplicate controls and exact cycles shorter than the
  two blocks can prevent identification. Reduce redundant inputs or
  fit without them.

## What the model estimates

For centered controls `u[t]`, the model uses

```text
x[t + 1] = A x[t] + B u[t] + w[t]
y[t]     = baseline + C x[t] + D u[t] + v[t]
```

Set `center=False` for a known zero equilibrium. By default the
observation and control offsets are their training means. The estimator
rescales each channel, forms block Hankel matrices, and projects future
measurements onto past data along the subspace of future controls.
A truncated singular value decomposition recovers latent states. A
joint least-squares fit estimates the four matrices and the covariance
of `(w[t], v[t])`. A small diagonal floor of 64 times floating-point
epsilon in normalized units keeps exact sensors numerically usable.

The filter incorporates the process and measurement cross-covariance
when conditioning the next state on each observation. Simulation starts
with uncertainty in the first unobserved state and draws joint Gaussian
shocks at each date. These intervals condition on the fitted parameters
and the supplied inputs. They exclude parameter and schedule uncertainty.
Gaussian paths can go below zero. For sparse counts, consider a count
model. Inspect the eigenvalues of `fit.transition` before extrapolating
far ahead because identification does not constrain the system to be
stable.

## Numerical checks

The controlled two-state example in
[`test_forecast_n4sid.py`](../tests/test_forecast_n4sid.py) uses 2,000
training rows, six block rows, zero offsets and 50 held-out dates.
For an independent comparison we ran
[NFourSID 1.0.2](https://nfoursid.readthedocs.io/en/latest/source/nfoursid.html)
on the same training data with `num_block_rows=6` and
`system_identification(rank=2)`. State coordinates can differ by a change
of basis. The table compares the immediate response `D` and eight delayed
responses `C A^j B` for a unit input.

| Noise standard deviation | Largest difference from generating response | Largest difference from NFourSID | Held-out RMSE |
| ---: | ---: | ---: | ---: |
| 0 | < 1e-14 | < 1e-14 | < 1e-14 |
| 0.05 | 0.00520 | 0.000266 | 0.0888 |

These checks concern one specified system. The two implementations use
different subspace factorizations. The tests also compare the full
covariance to a direct propagation of all shocks and 40,000 simulated
paths.

The method follows Van Overschee and De Moor, *N4SID: Subspace algorithms
for the identification of combined deterministic-stochastic systems*,
Automatica 30(1), 1994. The related
[Darts KalmanForecaster](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.kalman_forecaster.html)
can also identify a system. Falak implements the estimator in NumPy
and SciPy.
