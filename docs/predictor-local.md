# Compare a seasonal baseline with a trained model

Use a local baseline to check how much a trained model improves on a
simple forecast. Here each forecast covers two days. Two rolling windows
select the blend. Ten separate windows calibrate its intervals, and the last
two observations stay outside training until the update.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

steps = np.arange(54, dtype=float)
rows = pd.DataFrame({
    "unique_id": "train",
    "ds": pd.date_range("2025-01-01", periods=len(steps)),
    "y": 5 + steps * 0.3 + np.sin(steps),
})
models = {
    "weekly": forecast.model("seasonal", period=7),
    "ridge": forecast.regression(),
}
predictor = forecast.Predictor(2).fit(
    rows.iloc[:-2], models, windows=2, calibration_windows=10
)
summary = predictor.fit_summary().set_index("model")
assert summary.at["weekly", "strategy"] == "local"
print(summary)
print(predictor.predict(model="weekly"))
bounds = predictor.predict_intervals()
with TemporaryDirectory() as directory:
    path = Path(directory) / "forecast"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict_intervals(), bounds)
    restored.update(rows.iloc[-2:])
    print(restored.predict())
```

The weekly model repeats the values observed seven days earlier in each
series. The archive stores its recipe and history. Each call fits local
models to the available history, so a local statistical model can take
longer to predict than a prefit regression. Updates give the local model new
observations while the regression keeps its coefficients until `refit_full()`.
A regression with [date features](encoders.md) or
[target transforms](transforms.md) around it keeps them too. With both, put the
date features outside, as in `dates.wrap(forecast.transform(model, log1p=True))`.
In any other order the model trains again at every prediction.

## Compare your own forecasting function

Pass any function that takes the history, the requested rows and `freq`. It
returns those rows with a `prediction` column. The history holds every series
up to the forecast origin, so the function never sees later values.

```python
def same_day_last_week(history, future, *, freq):
    past = history.rename(columns={"y": "prediction"})
    past["ds"] += pd.Timedelta(7, "D")
    keys = ["unique_id", "ds"]
    return future[keys].merge(past[keys + ["prediction"]], on=keys)


mixed = forecast.Predictor(2).fit(
    rows, {"mine": same_day_last_week, "ridge": forecast.regression()}, windows=2
)
print(mixed.leaderboard()[["model", "mae"]])
print(mixed.predict(model="mine"))
```

If the returned table does not fit, the error says what came back, such as
"5 rows instead of 6" or the first series and date without a value.

The function runs again for each validation window and each prediction. It must
learn everything from the history of that call and keep nothing that it learned
for the next one. All windows and the forecast after the last date use the same
object, even under two names, so a level stored at the first window would be
wrong in all later ones. See the
[rules for your own functions](forecast-panel.md#compare-settings-and-select-a-forecast).

A predictor that contains a function is
[saved with its code](persistence.md#save-any-model) and loads with
`trusted=True`.


For nonnegative daily demand, add `models["demand"] = forecast.demand_model(lookback=28)`
before fitting. For each lead, the model chooses a baseline by replaying the
most recent 28 eligible forecasts for that series, or all eligible forecasts
when fewer exist. It skips historical origins where the 28-day target window
was still unpublished, using the same reporting delay as the current run.
Each training prefix needs at least 28 days plus the requested horizon and
any reporting delay, with at least one usable example per series and lead.

To add a neural candidate, install the [neural dependencies](neural.md) and
add `models["network"] = forecast.neural(context=5, hidden_size=4, epochs=1)`
before fitting. See [neural ensembles](predictor-neural.md) for a full example.

A local recipe uses target history and any known inputs supported by that
recipe. Past-only and static inputs are available to the other candidates.
Local candidates reject `known_by_horizon` and `sample_weight`, apart from the
[count models](count-regression.md#give-some-days-less-weight).
`forecast.masked_tabular` and models inside `forecast.transform` reject them
too. For recipes with known inputs, supply their values and release times at
prediction.

## Fit related series together

To predict several series on a shared calendar, try `forecast.varima()`
for cross-series effects or `forecast.direction_model()` for a pooled
direction classifier that also predicts a value. Both appear as `joint`
in `fit_summary()`. Supply the same validation dates for every series.
If a label arrives late, every series in the fit stops at the last
fully released date. The model forecasts through the gap before scoring
the requested leads.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

signal = np.sin(np.arange(60) / 4)
rows = pd.DataFrame({
    "unique_id": np.repeat(["north", "south"], 60),
    "ds": np.tile(pd.date_range("2025-01-01", periods=60), 2),
    "y": np.r_[signal, np.roll(signal, 1)],
})
models = {
    "vector": forecast.varima(order=(2, 0, 0)),
    "change": forecast.direction_model(lags=(1, 2), windows=(3,)),
    "baseline": forecast.model("naive"),
}
predictor = forecast.Predictor(2).fit(rows, models, windows=3)
print(predictor.leaderboard())
assert len(predictor.predict()) == 4
```

VARIMA needs at least two series. The saved predictor supports the
built-in direction classifier and retains the history and recipe for
each joint fit. Use the standalone direction interface for a custom
classifier.
