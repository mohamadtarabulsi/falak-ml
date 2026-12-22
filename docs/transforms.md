# Model changes and forecast levels

For a series with a weekly pattern, fit the change from seven days ago.
The pipeline converts each prediction back to its original units before
computing errors, comparing directions or constructing intervals.

```python
from falak_ml import forecast

candidates = {
    "level": forecast.model("ridge"),
    "weekly_change": forecast.transform(
        forecast.model("ridge"), differences=7, scale="robust"
    ),
    "adaptive": forecast.transform(
        forecast.model("ridge"), differences="auto", season_length=7
    ),
}
result = forecast.run(
    "examples/daily.csv", candidates, horizon=7, windows=4, direction=True
)
print(result.leaderboard)
```

At each origin, the wrapper fits each series using the available history.
It applies these steps in order.

1. `log1p=True` takes the natural logarithm of one plus the target. Every
   value must exceed −1.
2. `differences=(1, 7)` takes first differences, then the weekly changes in
   those differences. The training series loses eight rows. With `"auto"`
   Falak picks one lag or none for each series. It compares two guesses for
   the season ahead, last season's values and the latest value. If last season
   is closer, the lag is `season_length`, otherwise one. The change is kept if
   it has less than half the variance of the levels. The season needs three
   full cycles of history and lag one needs eight rows.
3. `scale=True` or `"standard"` uses the mean and population standard deviation.
   `"robust"` uses the median and interquartile range. `"minmax"` subtracts
   the minimum and divides by the range. `"mean_abs"` divides by the mean
   absolute value and keeps zero at zero. A zero denominator becomes one.

The wrapper aligns transformed series to the shortest remaining history.
Choose enough initial observations for the model's own lags after this step.
The release calendar and future covariates stay unchanged.

For each path, Falak reverses these operations across the entire forecast
including the gap since the latest available observation. A point estimate
on a log scale returns through `expm1` without a bias adjustment. For a mean
in the original units, average the restored sample paths. Marginal quantiles
support logs and scaling. With differencing, request samples and compute
quantiles after inversion so the paths retain dependence across leads.

```python
paths = forecast.probabilistic(
    "examples/daily.csv",
    {"change": forecast.transform(
        forecast.npts_samples(num_samples=200, seed=1), differences=7
    )},
    horizon=14,
)
print(paths.groupby(["unique_id", "ds"])["prediction"].quantile([0.1, 0.9]))
```

## Select differences on the training fold

Use `differences="kpss"` to test each series for level stationarity at every
origin. Inspect the orders on training rows before choosing a model.

```python
training = "examples/daily.csv"
print(forecast.difference_orders(training, season_length=7))
candidate = forecast.transform(
    forecast.model("ridge"),
    differences="kpss",
    season_length=7,
    max_diffs=2,
    max_seasonal_diffs=1,
)
```

The table reports the selected lags, ordinary and seasonal counts (`d` and
`D`) and rows remaining after differencing. Use `season_length="auto"` to
try the strongest peak of detrended autocorrelation above 0.5 with at least
three cycles, or omit it to skip the seasonal test. Falak applies a seasonal
difference if seasonal strength exceeds
[0.64](https://pkg.robjhyndman.com/forecast/reference/nsdiffs.html). Falak
estimates strength from phase means after centered moving-average detrending.
Each ordinary difference requires a
[KPSS level statistic](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html)
above 0.463 (5% critical value). The Bartlett bandwidth is
`floor(4 * (n / 100)**0.25)`. Both checks require at least eight observations.
These rules can miss weak seasonality. Compare them with a level model on
held-out windows.

## Transform positive or pooled targets

For strictly positive data, use `boxcox=True`. Falak divides each series
by its geometric mean, fits a [Box-Cox power](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.boxcox.html)
in [0, 2] by profile likelihood. A constant series uses power one. Negative
powers are left out because they have a largest value: a growing series would
soon have no forecast. A forecast below the range of the power becomes zero.

For one mapping shared across all series, supply a cloneable scikit-learn
transformer with `fit`, `transform` and `inverse_transform`. Each fold gets
a fresh clone fitted to a single column containing all available targets.
Both transformations must preserve the shape and return finite real values.
Each fit checks that the transformer [can undo its own
output](target-steps.md#check-your-own-transformer).
For marginal quantile forecasts, use an increasing transform.

```python
from sklearn.preprocessing import PowerTransformer

candidate = forecast.transform(
    forecast.model("ridge"), global_transformer=PowerTransformer()
)
```

Choose at most one of `boxcox`, `global_transformer` and `log1p`. The selected
transform runs before differences and local scaling.

## Update a fitted regression

Wrap a regression in the same recipe before calling
`preprocess_regression` or `fit_regression`. Each series may start on its own
date. All must end together.

```python
import pandas as pd

table = pd.read_csv(training, parse_dates=["ds"])
last_week = table["ds"] > table["ds"].max() - pd.Timedelta(7, "D")
history, observations = table[~last_week], table[last_week]
recipe = forecast.transform(
    forecast.regression(lags=[1, 7]), differences=[1, 7], log1p=True
)
model = forecast.fit_regression(history, recipe, horizon=7, fitted=True)
week = model.predict()
diagnostics = model.fitted_values()
model.update(observations)
next_week = model.predict()
```

Predictions, references and diagnostic values use the original target
units. Updates must contain consecutive observations for every selected
series. They advance lags and differences while preserving fitted scales,
powers, chosen difference orders and estimator weights. Refit to reestimate
these parameters.

For [selected leads](sparse-differences.md), the fitted regression trains
intermediate steps as well to invert the differences. Diagnostics omit
paths that cannot be reconstructed because an earlier prediction lacked a
released input. See [working with a fitted
transformation](transformed-regression.md) for updates, transfer to new
series and prediction callbacks. [Save a transformed
regression](transform-archive.md) to reuse the fitted model in another
process.
