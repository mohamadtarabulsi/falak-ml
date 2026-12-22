# Forecast established and newly launched items together

A weekly difference needs seven earlier observations. A lagged model on
the differences needs additional history. Keep a prediction for every item
at the common forecast origin and expose the method used for each one.

```python
import pandas as pd

from falak_ml.forecast import (
    forecast_with_short_items,
    regression,
    transform,
)


def history(item, count):
    return pd.DataFrame({
        "unique_id": item,
        "ds": pd.date_range(end="2024-03-31", periods=count),
        "y": range(count),
    })


series = pd.concat([
    history("A", 40), history("B", 11), history("C", 7), history("D", 2)
])
model = transform(
    regression(lags=[1, 3], windows=(), ewm=(), strategy="direct"),
    differences=[7, 1],
)
forecast = forecast_with_short_items(series, model, horizon=3, season=7)
routes = forecast.groupby("unique_id")["route"].first().to_dict()
assert routes == {
    "A": "regression",
    "B": "regression",
    "C": "seasonal_naive",
    "D": "naive",
}
print(forecast[["unique_id", "ds", "prediction", "route"]])
```

The minimum prediction history is the total fixed difference order plus
the model's feature history. Here it is 7 + 1 + 3 = 11. B can receive
predictions from the pooled model even though its own history is too
short to produce a training row. At least one item must have enough
extra observations to train every lead, three here for a direct or
stacked model and one for a recursive model. Otherwise all items use
the fallback. Other training errors propagate.

The fallback repeats the last cycle when a complete cycle exists.
Exactly seven observations are enough for the weekly point forecast,
so C repeats its first three values. Shorter series use the last value.
The default `season=1` always repeats the last value on fallback.

Pass histories with a common frequency and end date. Each label must be
released strictly before the shared forecast origin. The same column
and date checks apply to short items, including `known_at` on any future
covariates. Pass `future` for every item if using `known`. Select fixed
differences when using a transformed model so that the history requirement
is known before fitting.

## Compare models when some series are short

`Predictor` checks each model on earlier dates, so a new product with a few
rows stops the whole fit. Set `min_history` to train and compare models on
the longer series only. Every series still gets a forecast. The error names
a `min_history` or a number of windows that works for your data, including
the rows that `calibration_windows` takes.

```python
from falak_ml import forecast

predictor = forecast.Predictor(3, min_history=20)
predictor.fit(series, preset="fast", windows=2)
assert predictor.predict()["unique_id"].unique().tolist() == ["A", "B", "C", "D"]
ridge = predictor.short_series.query("model == 'ridge'")
assert ridge["method"].tolist() == ["fitted", "fitted", "baseline"]
print(predictor.short_series)
```

A series can also have enough rows for a last value and too few for the
other models of a preset. If you leave out `windows`, `fit` then takes one or
two windows where three would rule out models. A warning names the series, the
number of windows and a `min_history` that allows all three. If you set
`windows` or `cutoffs` yourself, the warning lists the models left out.
`candidates` keeps to three windows and lists them too, so that you can pass
its models to `fit`.

A fitted model forecasts a short series that covers its lags. A
[network](neural.md) needs `context` rows. Otherwise a
baseline repeats the last complete cycle, or the last value if there is none.
`short_series` lists the method for each series and model. A label that was
absent from training also uses the baseline.

The leaderboard and calibration errors come from the longer series alone.
Check `evaluate` for the score on all of them. After
`update(..., refit=True)`, `refit_full` or `refresh_predictor`, series that
reached `min_history` join training. `refit_predictor` adds them when it
trains every model. `LivePredictor`, `StaggeredPredictor` and
`adapt_predictor` need a predictor without this option.

`fit_quantiles` accepts the option too. Its short series always get the
baseline as their median. The range around it is how far the same baseline
missed on the longer series, measured against the average level of each
series.
