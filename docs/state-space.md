# State-space forecasts for related series

Use `sarimax` when each series has its own dynamics. Use `varmax` when a
change in one series may help predict another or when correlated errors
matter to the total. Both fit by maximum likelihood with statsmodels.

Install the optional dependency from the project root.

```bash
python -m pip install "falak-ml[diagnostics]"
```

## Forecast a total from joint paths

The two series below share some day-to-day variation. Fit a local random
walk and a joint autoregression on changes. Ask for marginal quantiles for
each series, then simulate future paths to estimate the 95th percentile
of their daily total. Add the two values **within each path** before
taking the percentile. Adding marginal percentiles would generally give
a different answer.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(7)
shocks = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=110)
values = 100 + np.cumsum(shocks, axis=0)
data = pd.DataFrame(
    {
        "unique_id": np.repeat(["A", "B"], 110),
        "ds": np.tile(pd.date_range("2025-03-01", periods=110), 2),
        "y": values.T.ravel(),
    }
)
local = forecast.sarimax((0, 1, 0), trend="n")
joint = forecast.varmax(difference=1)
points = forecast.predict(data, {"local": local, "joint": joint}, horizon=4)
bands = forecast.probabilistic(
    data, {"joint": forecast.state_space_quantiles(joint)}, horizon=4
)
paths = forecast.probabilistic(
    data,
    {"joint": forecast.state_space_samples(joint, num_samples=200, seed=7)},
    horizon=4,
)
totals = paths.groupby(["ds", "sample"]).prediction.sum()
print(totals.groupby("ds").quantile(0.95))
```

Each call fits fresh parameters on the released history. In a rolling
evaluation the models refit at every origin. The runner forecasts through
any publication gap before returning the requested dates, so uncertainty
accumulates through the gap as well.

## Choose the model and inputs

* [SARIMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html)
  accepts `order=(p, d, q)` and `seasonal_order=(P, D, Q, period)`. For
  weekly seasonality in daily data, try `seasonal_order=(1, 0, 0, 7)`.
  Its intercept applies to the autoregressive equation. In a stationary
  AR(1) without regressors, the long-run mean is the intercept divided
  by one minus the AR coefficient. Statsmodels ARIMA instead treats a
  constant as a regression term, so the fitted constants can differ.
  To use [only some lags](#pick-single-lags), put them in a list.
* [VARMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.varmax.VARMAX.html)
  fits at least two aligned series together. Choose pure VAR `(p, 0)` or
  pure VMA `(0, q)` by default. With
  `difference=1`, the target is the change since the previous date and
  outputs return to the original scale. Forecast variances include the
  covariance of changes across horizons.
* Both models accept `trend="n"` for no trend, `"c"` for a constant,
  `"t"` for linear time or `"ct"` for both. A constant in an equation for
  changes allows drift in levels.
* To incorporate a known driver, set `covariates=True` on the model and
  pass `known=("x",)` to the runner. Include a `known_at` timestamp
  strictly before the origin on every input row. Supply values
  for the complete training and future grid, including any gap. SARIMAX
  permits series-specific inputs. VARMAX needs common values across all
  series at each date. With `difference=1`, each change uses the driver
  level on its ending date.

## Match ARIMA and VARIMA point forecasts

Choose [`state_space_arima`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html)
for regression with ARIMA errors. With no differences, the default intercept
estimates a level. With differencing, the default omits the intercept. For
drift after one difference use `trend="t"`. A sequence like `[1, 1, 0, 1]`
includes the constant, linear and cubic terms. Each included power must
be at least `d + D`. The model fits each ID separately.

`state_space_varima((p, d, q))` fits a joint VARMAX with no trend by
default. For `d=1` it first differences each target, aligns each change
with the original regressor at its ending date and adds cumulative forecast
changes to the last published level. For drift, set `trend="c"`.
Both vector factories require explicit `allow_mixed=True` for positive
`p` and `q` together. Statsmodels issues an identification warning because
different parameter sets may describe the same process. Even a converged
fit can have ambiguous coefficients.

The following two eight-day windows reproduce the joint drift case. The
driver represents a plan published before the start of the entire series.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(7)
dates = pd.date_range("2025-03-01", periods=118)
x = rng.normal(size=(118, 1))
y = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=118)
y += x * np.array([1, 0.5])
values = 50 + np.cumsum(y, axis=0)
panel = pd.DataFrame(
    {
        "unique_id": np.repeat(["A", "B"], 118),
        "ds": np.tile(dates, 2),
        "y": values.T.ravel(),
        "x": np.tile(x[:, 0], 2),
        "known_at": dates[0] - pd.Timedelta(1, "D"),
    }
)
model = forecast.state_space_varima((1, 1, 0), trend="c", covariates=True)
rows = forecast.backtest(
    panel, {"joint": model}, horizon=8, windows=2, step=8, known=("x",)
)
print(rows.sort_values(["ds", "unique_id"])[["ds", "unique_id", "prediction"]])
```

For an independent comparison, use Darts 0.48.1 in a separate environment.
The two libraries share statsmodels 0.15.0 in this check. Both start a fresh
maximum-likelihood fit with backend default initialization, at most 50
iterations, no scaling and no seasonal terms. Build `dates`, `x` and
`values` as above. The reference for the second window is

```python
from darts import TimeSeries
from darts.models import VARIMA

target = TimeSeries.from_times_and_values(dates, values)
driver = TimeSeries.from_times_and_values(dates, x)
reference = VARIMA(p=1, d=1, q=0, trend="c")
reference.fit(target[:110], future_covariates=driver[:110])
print(reference.predict(8, future_covariates=driver[:118]).values())
```

For the earlier window use 102 training rows and 110 driver rows. The first
pair of predictions after 110 observations was 48.296718 and 48.183275.
Across both windows the largest absolute point difference was zero on
the reference machine for the following five settings.

| Darts reference | Target | d | trend |
| --- | --- | --- | --- |
| [ARIMA](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/arima.py) | `y[:, :1]` | 0 | `None` |
| ARIMA | `y[:, :1]` | 0 | `"ct"` |
| ARIMA | `values[:, :1]` | 1 | `"t"` |
| [VARIMA](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/varima.py) | `y` | 0 | `None` |
| VARIMA | `values` | 1 | `"c"` |

All cases used `p=1` and `q=0`. The regression tests allow small numerical
variation across platforms. This comparison covers conditional means.
Simulated paths can differ because of the state and random draws used to
start each simulation.

## Pick single lags

Monthly sales often depend on last month and on the same month last year.
A full AR(12) estimates the ten lags in between as well. Put the lags that
you want in a list instead. `sarimax` takes lists too, and so do the
seasonal orders, where a lag counts whole cycles.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(4)
steps = rng.normal(size=132)
for month in range(12, 132):
    steps[month] += 0.8 * steps[month - 12] - 0.3 * steps[month - 1]
sales = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2015-01-01", periods=132, freq="MS"),
        "y": 200 + np.cumsum(steps),
    }
)
models = {
    "two_lags": forecast.state_space_arima(([1, 12], 1, 0)),
    "last_month": forecast.state_space_arima((1, 1, 0)),
}
result = forecast.run(sales, models, horizon=6, windows=4, freq="MS")
print(result.leaderboard[["model", "mae"]].round(2))
```

```text
        model   mae
0    two_lags  1.52
1        auto  1.65
2    ensemble  1.75
3  last_month  2.25
```

`([1, 12], 1, 0)` gives the same forecasts as statsmodels and as
`ARIMA(p=[1, 12], d=1, q=0)` in Darts, with one exception. Statsmodels keeps
a full order stable, but with single lags its search can end at a model that
grows without limit. Falak then fits again with `enforce_stationarity=False`.
In 116 fits on 29 daily and monthly series, statsmodels alone gave 13
forecasts far outside the data and 13 errors. Falak gave neither.

## Interpret uncertainty

`state_space_quantiles` defaults to the 5th, 50th and 95th percentiles.
These Gaussian quantiles condition on the fitted parameters and supplied
future inputs. Check coverage on later observations. Model misspecification
and parameter uncertainty can change realized coverage.

`state_space_samples` uses
[conditional simulation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.mlemodel.MLEResults.simulate.html)
from the end of the observed history. Reuse a seed for repeatable draws
on the same inputs and dependency versions. The same sample index links
all dates and series in a joint fit. Local fits simulate independently.

Start with small orders and enough history to estimate the parameters.
The runner rejects constant targets, collinear inputs, failed convergence
and non-finite predictions. A search that stops before it converges first
continues up to twice from the point that it reached, each time for at most
`maxiter` iterations. Simplify the orders or rescale the data before raising
`maxiter`. A joint fit estimates a full innovation covariance and
a coefficient matrix per lag, so it works best for small groups.
