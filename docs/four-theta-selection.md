# Choosing FourTheta settings for each series

Use `forecast.select_four_theta` to choose trend and seasonal settings
separately for each series on the same calendar. This daily example has
a weekly pattern and reports that arrive two days late. Each candidate
must forecast through the reporting gap before scoring the seven days
of interest.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.date_range("2025-01-01", periods=84)
frame = pd.DataFrame(
    {
        "unique_id": "rentals",
        "ds": days,
        "y": 100 + np.arange(len(days)) + 20 * (days.day_of_week >= 5),
        "available_at": days + pd.Timedelta(2, "D"),
    }
)
search = forecast.select_four_theta(period=7, windows=3, alpha=0.5)
panel = forecast.prepare(frame, freq="D")
history, future = panel.window(panel.next_date, 7, include_releases=True)
scores = search.scores(history, future, freq="D")
print(scores.loc[scores["rank"] == 1])

models = {"search": search, "fixed": forecast.four_theta(period=7)}
result = forecast.backtest(frame, models, horizon=7, windows=2)
errors = (result.prediction - result.actual).abs()
print(errors.groupby(result.model).mean())
```

The first table shows the settings selected at the final forecast origin.
The second reports mean absolute errors on two earlier holdouts. Each
holdout reruns the search on its own training prefix. Use those outer
errors to compare models. The winning inner score benefits from choosing
among several settings.

## What the search compares

- By default the search tries theta values 1, 2 and 3. It considers linear
  and exponential trends, additive and multiplicative combinations, and
  additive, multiplicative or no seasonality. It removes equivalent
  settings at theta 0 and 1. Histories containing zero or negative values
  use only linear trends and additive or absent seasonal effects.
- Pass `period=1` to skip seasonal decomposition. With `period=None`,
  the model estimates the seasonal period separately on each fit.
  Omitting `alpha` fits the smoothing rate on each training prefix.
- All candidates use the same inner windows. A candidate must fit every
  window and produce finite forecasts for the full request. An infeasible
  candidate drops out entirely. A series with no valid candidate raises
  an error. Ties favor the earlier grid entry.
- The score pools the absolute errors across all inner forecast rows.
  Pass `metric="rmse"` for root mean squared error. By default the origins
  are one scored horizon apart. A smaller `step` scores some dates from
  more than one origin.

## Inspecting fitted values

Call `fitted_values` to see where the winning model misses the training
observations. Each row keeps its original series, date and units. The
residual equals the observation minus the fitted value.

```python
fit = search.fitted_values(history, future, freq="D")
print(fit.nlargest(3, "residual"))

short = forecast.select_four_theta(period=7, windows="fitted")
ranking = short.scores(history, future, freq="D")
print(ranking.loc[ranking["rank"] == 1])
```

For short histories, `windows="fitted"` ranks candidates on all released
training observations. This follows the fitted-error search in
[Darts FourTheta 0.48.1](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/theta.py#L455-L522).
It skips inner holdouts and has no `step` parameter. The in-sample score
uses the whole history to estimate the trend, seasonal pattern and
smoothing parameters. It can be optimistic. Use an outer backtest to
compare forecasts. The default search still uses rolling validation.

## Keeping release dates aligned

The search uses the latest continuous history released for **all**
series strictly before each inner origin. It predicts the intervening
dates and excludes those dates from the inner score. Any later holdout
stays outside the search.

`forecast.backtest` and `forecast.run` carry release dates automatically.
Pass prepared windows directly to `scores` as shown above. Release metadata
on prepared histories follows row position. Before reordering a history,
move `history.attrs.pop("forecast_releases")` into an `available_at` column.
Keep the forecast origin on the future frame so the search recognizes
any reporting gap.

## Saving a predictor

Suppose weekend counts now arrive a day late and weekday counts arrive
on the same day. All observations are available before the next forecast
origin, as required by `Predictor`. Use a seasonal fallback for histories
shorter than 30 days.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

delay = pd.to_timedelta((days.day_of_week >= 5).astype(int), unit="D")
recorded = frame.assign(available_at=days + delay)
model = forecast.local_fallback(search, period=7, min_history=30)
predictor = forecast.Predictor(7).fit(
    recorded, {"seasonal": model}, windows="auto"
)
with TemporaryDirectory() as directory:
    archive = Path(directory) / "search"
    predictor.save(archive)
    restored = forecast.Predictor.load(archive)
    pd.testing.assert_frame_equal(predictor.predict(), restored.predict())
```

The archive stores the history, search settings and fallback rule.
Each prediction reruns the search for each eligible series using its own
release dates. This lets the selected settings change as new counts arrive.
Automatic validation checks for enough released history to start the
inner search in each outer window. Series below `min_history` skip the
search and use the fallback directly.
