# Forecast trends and correlated time series

Use `forecast.kalman()` for a level and slope that can change over time.
Supply a `KalmanSystem` when you know how several observed series relate to
one or more hidden states. The same models support rolling backtests,
point forecasts, analytic quantiles and simulated paths.

Install with `pip install "falak-ml[forecast]"`. Run these examples
from the repository root or replace the CSV path with your own data.

## Fit a trend and get a 90% prediction interval

```python
from falak_ml import forecast

data = "examples/daily.csv"
model = forecast.kalman()
history = forecast.backtest(data, {"trend": model}, horizon=7, windows=4)
print(forecast.scores(history, by=("horizon",)))

interval = forecast.kalman_samples(quantiles=(0.05, 0.5, 0.95))
rows = forecast.probabilistic(data, {"trend": interval}, horizon=7)
print(rows.pivot(index=["unique_id", "ds"], columns="quantile",
                 values="prediction"))
```

Supply dates in `ds`, observations in `y` and a `unique_id` for each series.
By default each series gets its own fitted trend. Provide at least three
released observations per series at the earliest origin. When you supply
`available_at`, the panel uses only observations published strictly before
the origin. The filter forecasts across any publication delay before it
returns the requested dates. The models use only the target histories.

The columns give the lower limit, median and upper limit at each date.
The Gaussian model has equal mean and median. The limits include future
measurement noise and uncertainty about the state. They treat the fitted
noise parameters as fixed. Check empirical coverage with rolling forecasts
before using the intervals for planning.

## Simulate a total across stores and dates

Suppose the east store tracks a common demand level. The west store
tracks the same level plus a slowly changing difference. Represent both
hidden quantities as random walks. The first row of the observation matrix
selects the common level. The second adds the difference.

```python
from falak_ml import forecast

system = forecast.KalmanSystem(
    series=("east", "west"),
    transition=[[1, 0], [0, 1]],
    observation=[[1, 0], [1, 1]],
    process_cov=[[4, 0], [0, 1]],
    observation_cov=[[25, 0], [0, 36]],
    initial_mean=[60, 35],
    initial_cov=[[400, 0], [0, 100]],
)
paths = forecast.probabilistic(
    "examples/daily.csv",
    {"stores": forecast.kalman_samples(system=system, num_samples=2000, seed=9)},
    horizon=7,
)
weekly = paths.groupby("sample").prediction.sum()
print(weekly.quantile([0.05, 0.5, 0.95]))
```

Each sample ID represents one scenario across all dates and stores.
Sum within each scenario first, then take quantiles of the total. This
accounts for common shocks and for the persistence of those shocks.
Use `forecast.kalman(system=system)` for the corresponding point forecast.

The matrices above are illustrative. A supplied system keeps its matrices
fixed and updates its hidden state with each observation. Choose parameters
using information available before the first forecast. Supply the series IDs
as strings in observation-row order, even when the input uses integer IDs.
The model aligns by ID regardless of input row order.

## Save a joint predictor

Compare the point model over four rolling windows, then save the predictor
and its history for the next run.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

stores = forecast.Predictor(7).fit(
    "examples/daily.csv", {"stores": forecast.kalman(system=system)}, windows=4
)
with TemporaryDirectory() as location:
    path = Path(location) / "stores.fv"
    stores.save(path)
    restored = forecast.Predictor.load(path)
    print(restored.predict())
```

The archive stores the matrices and their observation order. Each series needs
at least one released observation at the first origin. Keep the same series
IDs and aligned dates when you update the predictor. For a different set
of stores, fit a new system with the corresponding observation rows.

## Inspect the filtered state and handle missing measurements

For raw arrays, pass one row per time step in the order specified by the
observation matrix. Use `NaN` for a missing measurement. The array API
has no timestamps, so pass only data already released at the forecast origin.

```python
import numpy as np

trace = system.filter([[47, 90], [56, np.nan], [np.nan, np.nan], [55, 95]])
print(trace.mean[-1], trace.covariance[-1], trace.log_likelihood)
mean, covariance = trace.predict(horizon=7)
samples = trace.sample(horizon=7, num_samples=2000, seed=9)
print(mean.shape, covariance.shape, samples.shape)
# (7, 2) (7, 2, 2) (2000, 7, 2)
```

At a partially observed step, the filter updates using the observed
components. A fully missing step advances the state without conditioning.
Each row of `trace.mean` and `trace.covariance` uses information through
that row only. Forecasts start one step after the final row.
`trace.predict` returns observation means and a covariance matrix for
each lead. Use `trace.sample` to capture dependence across leads.

## Model details

With state vector $x_t$ and observations $y_t$, the system follows

$$x_{t+1} = F x_t + w_t, \qquad y_t = H x_t + v_t.$$

The initial mean and covariance describe the state immediately before the
first measurement. `transition` gives $F$ and `observation` gives $H$.
The independent zero-mean Gaussian shocks have covariances `process_cov`
and `observation_cov`. Initial and process covariance may be singular.
Measurement covariance must be positive definite. The filter uses a
Cholesky solve and the Joseph covariance update to limit rounding error.

The automatic model uses a diffuse initial level and slope. At each step
the current slope advances the level and a Gaussian innovation changes
the slope. The second differences remove the unknown initial line.
For second-difference matrix $D$ and slope-to-measurement variance ratio
$r$, their covariance is proportional to $DD^T + rI$. Falak fits the
scale by Gaussian likelihood and compares ratios of zero and 21 values
spaced evenly in log scale from $10^{-6}$ to $10^4$. The nonzero ratios
use banded Cholesky solves. The zero ratio reduces to least squares.

With three observations there is only one second difference. Falak then
uses a fixed slope and estimates measurement variance. Perfectly linear
data give deterministic continuation and zero interval width. A Gaussian
trend can forecast negative values and has no seasonal component. Compare
it with a seasonal baseline when the history has a recurring weekly cycle.
