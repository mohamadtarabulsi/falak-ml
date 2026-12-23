# Forecast series that end on different dates

A shop that last reported on Saturday needs a forecast starting Sunday.
A second shop that reported through Tuesday needs one starting Wednesday.
`StaggeredPredictor` fits a separate [predictor](predictor.md) for each
starting date. All series share a frequency.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast

data = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": pd.date_range("2025-01-01", periods=days),
                "y": [12 + i % 7 + i / 10 for i in range(days)],
            }
        )
        for store, days in [("east", 60), ("west", 75)]
    ],
    ignore_index=True,
)
fit = forecast.StaggeredPredictor(forecast.Predictor(2)).fit(
    data,
    {"ridge": forecast.regression()},
    windows=2,
    calibration_windows=4,
)
print(fit.fit_summary()[["issue_at", "n_targets", "n_series"]])
print(fit.predict_intervals(level=0.5))
print(fit.predict_quantiles(quantiles=(0.25, 0.75)))

with TemporaryDirectory() as directory:
    path = Path(directory) / "stores.zip"
    fit.save(path)
    restored = forecast.StaggeredPredictor.load(path)
    pd.testing.assert_frame_equal(fit.predict(), restored.predict())
```

The first fit uses both shops through day 60 to forecast east for days
61 and 62. West's extra 15 observations enter only the second fit, which
forecasts west for days 76 and 77. The earlier shop has no observations
through day 75, so that fit uses only west.

## Compare models of ranges

`fit_quantiles` compares models that forecast a whole range, as
[automatic quantile selection](auto-quantiles.md) does. Each distinct last
date gets its own search. `predict_quantiles` then joins the forecasts, so
that every series starts on the day after its own last value.

```python
shops = forecast.StaggeredPredictor(forecast.Predictor(2))
ranges = shops.fit_quantiles(
    data, preset="local", quantiles=(0.1, 0.5, 0.9), windows=2
)
print(ranges.leaderboard[["issue_at", "model", "pinball"]])
print(ranges.predict_quantiles())
```

With automatic windows, a shop needs more rows than the forecast has steps to
be part of a test. A newer shop gets a separate forecast and a warning. The
pretrained model of a preset such as `best` forecasts it, or the model you name
in `prefer`. Without one the forecast repeats its last value. In the leaderboard
its error is empty, because nothing was tested.

When new sales arrive, pass all rows to `predict_quantiles` to forecast
again with the models that won. The shops may then end on other dates than
before. `save` and `StaggeredQuantiles.load` keep the result in one file.

## Control how histories are pooled

The default `pool=True` includes another series when it has a complete,
released history ending just before the forecast, at least as long as the
shortest target history for that date. Included series contribute to model
selection, fitting and calibration. `n_series` counts all of them and
`n_targets` counts only the ones being forecast. Pass `pool=False` to
the constructor to train each group solely on series with matching ends.

`leaderboard()` and `validation_predictions()` include the evidence used
for each fit. Compare models within the same `issue_at`. The fits share
`time_limit`, and each takes an even part of the seconds that are left.
`patience` applies separately to each fit. A named model must have finished
training in every group to forecast the whole panel. With `metric="mase"`
or `"rmsse"`, each fit measures the seasonal change of a series up to its
own issue date.

For known future inputs, start with `make_future_dataframe()`, fill in
the required columns and pass the table to `predict`. Only the target
series need future rows at each date. All training observations must
have been released before that series' own next date. To forecast past
a publication delay, use [staggered forecasts](staggered.md).

A [joint model](predictor.md) such as VARIMA needs all of its peers at
prediction time. Falak keeps those peers in the fit, then returns each
target only at its own issue date. A peer's planned inputs may come from
its stored history or from your future table. They must have been
available at the **earlier** issue date. The model never sees later
observed targets. Each group still needs enough aligned history and
enough series to fit the joint model.
