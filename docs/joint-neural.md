# Forecast related targets together

When yesterday's demand at one shop helps predict today's demand at
another, fit `forecast.joint_neural` to both. Every training example
contains both shops' histories. A shared temporal encoder predicts a
vector of future values for each lead. The Gaussian and Student-t heads learn how
forecast errors move together. This matters when estimating uncertainty
for the total.

Use the [neural installation instructions](neural.md). Start with a small
example where shocks to the first series reach the second a day later.
Both shops have promotions scheduled in advance.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(7)
n = 100
dates = pd.date_range("2025-01-01", periods=n)
shock = rng.normal(size=n)
promo = rng.integers(0, 2, size=2 * n)
data = pd.DataFrame({
    "unique_id": np.repeat(["east", "west"], n),
    "ds": np.tile(dates, 2),
    "y": 20 + np.r_[shock, 0.0, shock[:-1]] + 2 * promo,
    "promo": promo,
    "known_at": "2024-12-15",
})
recipe = forecast.joint_neural(
    "gru", context=14, block_size=2, epochs=5,
    validation_windows=2, patience=2, seed=7,
)
scores = forecast.backtest(
    data, {"joint": recipe}, horizon=4, windows=3, known=["promo"]
)
print(scores.groupby("unique_id")["prediction"].count())
```

The backtest fits a fresh network at each origin. Each fit reserves two
nonoverlapping two-day blocks for early stopping. Optimization uses only
the common released history before the first validation origin. The model
rolls through any publication gaps before measuring mean absolute error
on each block. Its best epoch is selected by the average of these errors.
With `validation_windows=0`, optimization uses the full released prefix.

## Weight training and reserve a separate validation set

Give weekends twice the training weight. Select the best epoch by
weighted validation MAE, counting each error at the east shop three
times as much as one at the west shop.

```python
first = dates[-4]
train = data[data.ds < first].copy()
train["cost"] = np.where(train.ds.dt.day_of_week >= 5, 2.0, 1.0)
check = data[data.ds >= first].copy()
check["priority"] = np.where(check.unique_id == "east", 3.0, 1.0)
weighted = recipe.fit(
    train, known=["promo"], sample_weight="cost",
    validation_data=check, validation_weight="priority",
)
print(weighted.training.validation_mae)
```

Both `fit` and `fine_tune` accept these three arguments. Each shop must
have exactly `validation_windows * block_size` validation rows immediately
after the common training end. All training labels must be available
before the first validation forecast and all validation labels before
deployment. Later validation forecasts can use earlier validation
labels only after release. Use a later test period for an independent
estimate of accuracy.

Weight columns must contain finite, nonnegative numbers. A joint Gaussian
or Student-t likelihood scores one vector per date, so use the same
training weight for every shop on a date. With `likelihood=None` you
can train with different costs per shop. Validation always supports
per-shop costs. Its score is the sum of weighted absolute errors divided
by total validation weight across all shops and dates.

Training weights are normalized to mean one over scored targets, counting
repeated leads in overlapping windows. All-zero target windows are
skipped, but their observations remain available as history. Each split
needs positive total weight. With an explicit holdout, omitting either
weight column gives that split unit weights. With an automatic split,
`sample_weight` applies to both splits. Omit weight columns at prediction
time and pass the combined history, including validation rows.

## Save a fit and forecast new dates

```python
from pathlib import Path
from tempfile import TemporaryDirectory

model = recipe.fit(data, known=["promo"])
print(model.training)
with TemporaryDirectory() as directory:
    archive = Path(directory) / "shops.npz"
    model.save(archive)
    restored = forecast.load_joint_neural(archive)

upcoming = pd.date_range(dates[-1], periods=5)[1:]
future = pd.DataFrame({
    "unique_id": np.repeat(["east", "west"], 4),
    "ds": np.tile(upcoming, 2),
    "promo": [0, 1, 1, 0, 0, 0, 1, 1],
    "known_at": "2025-04-01",
})
points = restored.predict(data, horizon=4, future=future)
paths = restored.predict_samples(
    data, horizon=4, future=future, num_samples=500, seed=31
)
totals = paths.groupby(["ds", "sample"])["prediction"].sum()
print(totals.groupby("ds").quantile([0.1, 0.5, 0.9]).unstack())
```

Each sample number identifies one trajectory across shops and dates.
Sum values within a sample before computing quantiles for the total.
Passing `quantiles=[0.1, 0.5, 0.9]` to `predict_samples` instead returns
marginals per shop. For rolling distributional evaluation pass
`forecast.joint_neural_samples(recipe, num_samples=500)` as a model to
`forecast.probabilistic`.

The archive stores CPU weights, model settings, training diagnostics and
a digest of the normalized training prefix. Loading restores a frozen
CPU model. Supply the complete original history, optionally extended with
new observations. Changing fitted targets, dates, publication times or
covariates requires refitting. The archive includes a checksum to detect
corruption. Use files from trusted sources.

## Fit a linear model across shops

Each forecast can use every shop's history. NLinear fits one projection
from the flattened history to the entire forecast block. DLinear first
splits each channel into a moving average and a residual, then fits a
separate projection to each part. An even kernel of four uses one earlier
and two later values around each date **inside the input window**, repeating
endpoints at the edges. The filter never reads the forecast period.

```python
for name, settings in [("nlinear", {}), ("dlinear", {"kernel_size": 4})]:
    linear = forecast.joint_neural(
        name, context=14, block_size=3, epochs=5, const_init=True, **settings
    ).fit(data, known=["promo"])
    print(name, linear.predict(data, horizon=4, future=future))
```

For each input window Falak centers each target at its last observation,
scales it by its own spread and restores its units for forecasts. A point
model keeps a target without any spread in the window
[at its level](neural.md#how-the-forecasts-work).
Scheduled features such as promotions contribute directly at their own
lead. Static features have a separate projection across all leads.
`const_init=True` starts each projection with equal input weights.
The fourth day uses a second block conditioned on the first three
predictions. Set `likelihood=None` for a smaller point model. The default
Gaussian head also estimates a full covariance matrix at each lead,
so its output size grows quadratically with the number of shops.

## Mix scheduled promotions, past traffic and shop details

Use `fit` to train with all four input types. Both shops report traffic
and sales two days late. Only promotions need a future schedule.

```python
features = data.assign(
    traffic=rng.poisson(100, size=len(data)),
    area=np.where(data.unique_id.eq("east"), 140, 75),
    format=np.where(data.unique_id.eq("east"), "outlet", "store"),
    available_at=data.ds + pd.Timedelta(2, "D"),
)
first = recipe.fit(
    features.loc[features.ds < dates[70]],
    known=["promo"],
    past=["traffic"],
    static=["area"],
    categorical=["format"],
)
current = first.fine_tune(
    features, new_only=True, epochs=3, validation_windows=2,
    patience=2, lr_schedule="plateau", lr_period=1,
)
forecasts = current.predict(features, horizon=4, future=future)
print(forecasts)
```

Each `past` value is released with its row's target. A single late shop
cuts off the observed channels for both shops. During validation and
prediction, a separate indicator distinguishes observed values from
missing inputs. Traffic stays hidden as the model forecasts through the
two-day gap and feeds earlier predictions into subsequent blocks. These
blocks use each shop's average traffic over the context in its place.
`static` numbers and `categorical` labels must be constant within each
shop. Supply them on the history rows. The saved vocabulary determines
the one-hot columns, so an unknown label raises an error. For mixed
inputs, pass the original columns to `fit`, `predict` and `predict_samples`.
For rolling forecasts, pass the same feature groups to the runner.

`fine_tune` creates a new model and leaves the original weights intact.
By default, it trains on every eligible block in the supplied data. With
`new_only=True`, every output in a training block must have been released
after the parent cutoff. Older values can still supply context.
Validation origins must also follow that cutoff. To resume an interrupted
update, call `fine_tune` on the same parent with the same data, settings
and `checkpoint` path, and set `resume=True`. With `resume="auto"` the same
call starts the update if there is no checkpoint yet.

To adapt the model to another group of shops, set `allow_new_targets=True`.
The target count must stay fixed. Channels correspond by sorted string
ID, so name the replacement shops to preserve the intended order. The
new model expects the replacement history and the original input schema.

## Compare mixed inputs at rolling origins

Use a single table with observed targets and a future schedule. Rows for
future dates have blank targets. The runner uses the same publication
cutoffs for the joint model, the pooled model and the seasonal baseline.

```python
fields = dict(
    known=["promo"], past=["traffic"], static=["area"], categorical=["format"]
)
feed = pd.concat([features, future], ignore_index=True)
suite = {
    "joint": recipe,
    "pooled": forecast.neural("deepar", context=14, block_size=2, epochs=2),
    "seasonal": forecast.defaults()["seasonal"],
}
results = forecast.run(feed, suite, horizon=4, windows=3, **fields)
print(results.leaderboard)
samples = forecast.probabilistic(
    feed,
    {"joint": forecast.joint_neural_samples(recipe, num_samples=32)},
    horizon=4,
    **fields,
)
```

Use `backtest(features, suite, horizon=4, windows=3, **fields)` to score
only historical windows. Use `predict(feed, suite, horizon=4, **fields)`
for the next four days. At each origin, the runner trims all series to
their common released history before checking static values or learning
category codes. Fill in promotions through the entire forecast horizon.
Leave future traffic blank. Each past value becomes available with the
corresponding target.

Joint and pooled neural recipes and lag regressions can use all four
input groups. Baselines and custom two-frame forecasters still receive
only target history and scheduled columns. To reuse a fitted neural
model, supply the same roles and labels it learned during training.

## Estimate the uncertainty of total demand

For shops that experience simultaneous large surprises, try
`likelihood="student_t"`. It learns a multivariate Student-t distribution
per lead. The shops share a random shock magnitude in each draw, so even
uncorrelated shops can have extreme errors together. The network learns
degrees of freedom above 2.1 to keep each covariance finite. Check the
resulting coverage against Gaussian forecasts at rolling origins.

```python
heavy = forecast.joint_neural(
    "gru", likelihood="student_t", context=14, block_size=6,
    epochs=3, seed=7,
).fit(features, **fields)
moments = heavy.predict_parameters(features, horizon=4, future=future)
variance = moments.groupby("ds")["covariance"].sum()
print(np.sqrt(variance))
```

`predict_parameters` returns one row per date and ordered pair of
`unique_id` and `other_id`. The columns `loc` and `stddev` describe the
first shop in target units. The `correlation` and `covariance` columns
describe the pair. Gaussian models return these same columns. Student-t
models add `df`, shared across shops for a given date. With scale factor
L in target units, the covariance matrix is L Lᵀ for Gaussian forecasts
and L Lᵀ × df / (df − 2) for Student-t forecasts. Sum every entry,
including both off-diagonal terms, for the variance of the two-shop sum.

Here the six direct leads cover the two-day reporting delay and all four
forecast dates. When forecasting through multiple blocks, these moments
condition on earlier predicted locations. Use `predict_samples` to
propagate uncertainty across blocks, and keep the sample identifier
when summing across dates.

## Forecast shares that add up to one

Market shares, budget splits and energy mixes are parts of one total. Set
`likelihood="dirichlet"` to forecast all the parts together. Every point
forecast and every sampled path is positive and sums to one on each date.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=90)
sales = pd.DataFrame({
    "bakery": 40 + 10 * np.sin(np.arange(90) * 2 * np.pi / 7),
    "cafe": 30.0,
    "market": np.linspace(20, 45, 90),
}, index=dates)
shares = sales.div(sales.sum(axis=1), axis=0)
data = shares.rename_axis("ds").reset_index().melt(
    "ds", var_name="unique_id", value_name="y"
)
model = forecast.joint_neural(
    "gru", likelihood="dirichlet", context=14, block_size=7, epochs=20,
).fit(data)
points = model.predict(data, horizon=7)
paths = model.predict_samples(data, horizon=7, num_samples=200)
print(points.pivot(index="ds", columns="unique_id", values="prediction"))
print(paths.groupby(["ds", "sample"])["prediction"].sum().describe())
```

Targets must be positive and sum to one on every date, so divide by the
daily total first. The network starts from the latest shares and learns how
they move and how certain it is. `predict_parameters` reports that certainty
as `concentration`: the share of one part has variance m(1 − m) /
(concentration + 1), where m is its expected share. A rise in one share
lowers the others, so correlations between parts are negative.

## Choosing a workflow

- Use at least two `unique_id` values on one regular calendar. All series
  must have the same dates. For unequal histories or many unrelated
  series, use [shared per-series training](neural-panel.md).
- Supply numeric scheduled features via `known`, with `known_at` strictly
  before each origin that uses them. These values are visible across
  targets. The earliest missing publication in any component cuts off
  the usable history for all. Later unreleased targets never enter the
  context. Use `available_at` for delayed observations.
- Provide one future row per target and lead when using known features.
  Without scheduled features, future dates are generated automatically.
- Choose `gru`, `lstm`, `rnn`, `mlp`, `tcn`, `dlinear` or `nlinear`.
  In the first three, all targets share one [linear map of the
  past](neural-recurrent.md#configure-the-output). For point training use
  `likelihood=None, loss="mse"`. The default Gaussian head produces one
  lower-triangular factor per lead, with positive diagonals and bounded
  off-diagonals. Its parameter count grows quadratically with the number
  of targets. Both Gaussian and Student-t samples can be negative.
  A Dirichlet head needs one extra output instead of a full factor.
- Predictions within a direct block have independent innovation vectors
  across leads conditional on the context. Each vector can correlate
  targets. Longer horizons feed each complete block back into the next
  context. Set `block_size=1` to condition every new step on the preceding
  simulated values. Point prediction feeds back predicted locations, so
  it can differ from the mean of simulated paths.
