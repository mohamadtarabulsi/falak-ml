# Estimate a signal and fill gaps on a time grid

Use `pip install "falak-ml[forecast]"`. Supply one value per row or a
wide numeric frame with one column per component. Use an increasing, unique
time index. Insert absent dates as rows with NaN so that moving windows and
Kalman transitions count the missing steps. For example, use
`data.pivot(index="ds", columns="unique_id", values="y").asfreq("D")`
for a daily panel.

| Method | Data used for an estimate at row t | Uncertainty |
| --- | --- | --- |
| `moving_average_filter` | Current and preceding rows by default | None |
| `gaussian_process_filter` | All observed rows in that component | Pointwise intervals and joint paths |
| `kalman_filter` | Rows through t by default, all rows with `smooth=True` | Pointwise intervals and joint paths in smoothing mode |

Each method returns a `FilterResult` with two frames. Use `mean` for the
estimated signal at every date. Use `imputed` to preserve observations and
fill only missing cells. The results are historical estimates. For future
predictions see [Forecast trends and correlated time series](kalman.md).

## Choose a rolling window

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

values = pd.DataFrame(
    {
        "north": [21, 23, np.nan, 24, 28, 27, 25, 26],
        "south": [19, np.nan, 21, 20, 24, 23, np.nan, 25],
    },
    index=pd.date_range("2025-01-01", periods=8),
)
rolling = forecast.moving_average_filter(values, window=3, min_periods=1)
print(rolling.imputed.iloc[2]["north"])  # 22.0
```

The averaging window includes the current row and skips missing cells.
Windows with fewer observations than `min_periods` stay empty. For offline
smoothing set `centered=True`. A centered window uses up to
`(window - 1) // 2` later rows, including at the left edge.

## Interpolate with a Gaussian process

```python
from sklearn.gaussian_process.kernels import Matern

elapsed = (values.index - values.index[0]).total_seconds() / 86400
gp = forecast.gaussian_process_filter(
    values,
    coordinates=elapsed,
    kernel=Matern(length_scale=2.0, nu=1.5),
    noise=0.05,
    samples=500,
    seed=9,
)
lower, upper = gp.interval(coverage=0.9)
print(pd.concat([lower["north"], gp.mean["north"], upper["north"]], axis=1))
print(gp.samples.shape)  # (500, 8, 2)
```

The kernel uses row positions unless you supply increasing numeric
`coordinates`. Here the length scale is in days, including for irregular
observations. Each component needs at least one observation. The
[Gaussian process regressor](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html)
fits each column separately with fixed kernel parameters. Its default kernel
is a unit-scale radial basis function. By default the model standardizes
each component using the observed values. Set `normalize_y=False` to work
in the original units with a zero prior mean.

`noise` is a positive measurement **variance** on the fitted scale. Uncertainty
excludes this extra variance. Any white-noise term you add to the kernel is
included in the signal. The draws preserve dependence over time within a
component. The components themselves are independent. Exact regression is
cubic in the number of observations per component and needs quadratic
storage. Drawing paths also requires a covariance over the entire grid.
Use a shorter history or a Kalman model for large grids.

## Share a latent level between sensors

Both sensors below measure a common random walk. A second random walk tracks
the bias of the south sensor. A missing reading at one sensor can be informed
by a reading at the other.

```python
system = forecast.KalmanSystem(
    series=("north", "south"),
    transition=[[1, 0], [0, 1]],
    observation=[[1, 0], [1, 1]],
    initial_mean=[20, -2],
    initial_cov=[[10, 0], [0, 4]],
    process_cov=[[1, 0], [0, 0.2]],
    observation_cov=[[1, 0], [0, 1]],
)
forward = forecast.kalman_filter(values, system)
posterior = forecast.kalman_filter(values, system, smooth=True, samples=500)
print(forward.mean)
print(posterior.imputed)
difference = posterior.samples[:, :, 1] - posterior.samples[:, :, 0]
print(np.quantile(difference, [0.05, 0.95], axis=0))
```

Order columns to match `system.series`. Arrays use observation matrix order.
A completely missing row advances the state without a measurement. The
backward Rauch–Tung–Striebel pass uses later observations to smooth earlier
states. Backward simulation draws entire paths conditional on the same data.
Both modes estimate the underlying signal H x. Intervals describe marginal
signal uncertainty with fixed parameters. They exclude measurement noise
and do not give a simultaneous band. For correlated measurement errors,
`imputed` still fills with the latent signal.

## Estimate noise on training data

```python
training = values.iloc[:6]
fitted = forecast.fit_kalman_noise(training, system, iterations=10)
print(fitted.process_cov)
print(fitted.observation_cov)
print(fitted.filter(training.to_numpy()).predict(horizon=2))
```

[Expectation maximization for linear dynamical systems](https://www.cs.toronto.edu/~hinton/absps/tr-96-2.pdf)
alternates smoothing and covariance updates. The fit estimates the full
process covariance and independent observation variances. It keeps the
initial state distribution, dynamics and observation matrix fixed. Start
with diagonal measurement noise. Supply at least two rows with observations
and at least one reading per component. Use longer histories to distinguish
process noise from sensor error. The positive `floor` bounds process
eigenvalues and measurement variances. A fixed iteration count does not
guarantee convergence.

## Keep later observations out of backtests

The filters operate on rows and do not inspect release timestamps. For a
forecast origin, first limit the grid to dates before the origin and mask
any label with `available_at >= origin` or an unknown release time. Refit
noise parameters inside that window. A centered average, GP fit or backward
smoother on the full dataset can leak later observations into earlier
features. For a feature at row t that must exclude the current target, use
a trailing or forward estimate shifted by one row and account separately for
publication delays. Grade forecasts only against observed targets. See
[calendar gaps](calendar-gaps.md) for a workflow that tracks filled cells.
