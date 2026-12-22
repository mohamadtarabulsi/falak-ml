# Evaluate a predictor on an independent panel

Use `Predictor.evaluate_panel` to test how well a fitted predictor transfers
to unseen series or a later time span. Supply a complete history for each
series, including the actuals for the windows to score. The original predictor
keeps its history, fitted parameters and ensemble weights. The evaluation
panel stays out of model selection, training and interval calibration.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def series(key, start):
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range(start, periods=60),
            "y": np.sin(np.arange(60) / 10),
        }
    )


train = pd.concat(
    [series("a", "2023-01-01"), series("b", "2023-01-01")],
    ignore_index=True,
)
predictor = forecast.Predictor(3, metric="mae").fit(
    train,
    models={"ridge": forecast.regression(), "recent": forecast.model("naive")},
    windows=2,
)
fresh = series("c", "2023-02-01")
rows = predictor.panel_predictions(fresh, windows=3, step=1)
assert len(rows) == 27  # Three models, three windows, three leads.
print(predictor.evaluate_panel(fresh, windows=3, step=1))

later = series("a", "2024-01-01")
print(predictor.evaluate_panel(later, windows=2))

mixed = pd.concat([later, series("c", "2024-01-01")], ignore_index=True)
both = predictor.panel_predictions(mixed, windows=2)
assert len(both) == 36  # Two series, three models, two windows, three leads.
print(predictor.evaluate_panel(mixed, windows=2))
print(predictor.evaluate_panel(mixed, windows=2, models=["ridge", "ensemble"]))
```

## How windows work

The last window ends at the panel's common final date. Each earlier window
starts `step` observations before the next one. The default step equals the
forecast horizon. Each series needs at least
`horizon + (windows - 1) * step` observations for the scored suffix plus
enough earlier context for every model. The first forecast date must be at
or after the fitted predictor's origin.

Each forecast uses only the supplied history preceding its window. Historical
targets and inputs must be released strictly before the forecast date.
Known future features must also be available by that cutoff. A scored target
can arrive later, provided it has been released before any subsequent window
that uses it as history. Local recipes run on the current history at each
origin. Global models keep their fitted parameters. Transferred models
initialize local state from the first context and update it as observations
arrive.

`panel_predictions` returns predictions with actuals for every member and the
ensemble. `evaluate_panel` runs the forecasts and ranks them using the fitted
objective. Overlapping windows count a target once per origin and lead.
Use a final untouched panel if you use these rankings to choose a model.

## Supported inputs

- Use the training frequency and feature roles, including any required weight
  column and release timestamps. Series can start on different dates and must
  be regular through the same final date.
- For new IDs, all fitted members must support transfer. The same ID encoding,
  feature vocabulary and model restrictions apply as in `Predictor.transfer`.
- For current IDs, supply all series or a supported subset. Keep static values
  unchanged. The history can begin after a gap because it replaces the
  training context. Joint models can require the entire set of series.
- A mixed panel uses the same window boundaries and frozen votes for both
  groups. The predictor replaces context for current IDs and transfers to
  new IDs separately. It scores the combined forecast rows once, so a group
  with more series contributes more rows. A failed transfer rejects the
  entire evaluation.
- For the immediate continuation of a training panel without replacement history, use
  `Predictor.evaluate` instead.

## Evaluate a subset of candidates

Pass a name or a sequence to `models` in `evaluate`, `evaluate_panel` or
`panel_predictions`. Only those candidates run. Select `"ensemble"` to
evaluate the frozen blend, which still requires each member with a vote.
Selecting both the blend and one of its members runs that member once per
window and partition. No votes or fitted states change. Omitting `models`
runs every candidate and the blend.

For example, a joint model requires all fitted series. To score a single
existing series on its own, request a compatible univariate or global
regression candidate by name. All declared inputs must still be present.

## Forecast before the outcomes arrive

Pass the replacement history to `make_future_dataframe` for a grid of all
requested IDs and target dates. Then pass that same history to
`predict_panel`. No outcomes from the forecast horizon are needed. The
following continues the mixed-panel example above.

```python
history = mixed.groupby("unique_id").head(-3)
grid = predictor.make_future_dataframe(history)
forecasts = predictor.predict_panel(history, grid, models="ensemble")
assert len(forecasts) == len(grid) == 6
print(forecasts[["unique_id", "ds", "prediction"]])
```

When the predictor uses planned features, add them to the grid along with
their `known_at` timestamps. Supply exactly one row per key and omit the
target column. Without planned features, `predict_panel(history)` builds
the dates itself. The default returns every candidate and the ensemble.
Use `models` to choose a compatible subset.

Replacement histories must end together, with every observation released
strictly before the new forecast origin. The origin cannot precede the fitted
predictor's origin. The template checks the calendar and release times.
Prediction also checks transfer support, frozen categories and model-specific
history requirements. Training weights are unnecessary for prediction. The
predictor retains its original state for later calls.

## Late, new and corrected data

`Predictor.update` needs the next rows of every fitted series. When a store
reports late, a new one opens or an old value changes, pass the complete
histories to `predict_panel` instead. The trained weights and votes stay as
they are.

- **Corrected values.** Pass the corrected histories.
- **New series.** Add its history to the table. It needs enough rows for the
  lags of each model you request.
- **Late series.** Histories in one call must end together. Call
  `predict_panel` once per final date, as below. After the late rows arrive,
  call `update` with that day for every series.

Store b has not reported its latest day here, so its forecast starts one day
earlier than that of store a.

```python
arrived = pd.DataFrame(
    {"unique_id": ["a"], "ds": [predictor.origin], "y": [0.1]}
)
table = pd.concat([train, arrived], ignore_index=True)
ends = table.groupby("unique_id")["ds"].transform("max")
forecasts = pd.concat(
    [predictor.predict_panel(rows) for _, rows in table.groupby(ends)]
)
print(forecasts.groupby("unique_id")["origin"].first())
```

`predict_panel` stores nothing. Keep the full table yourself and pass it each
time. `predict` and `update` go on from the stored history, so a corrected
value or a new series only becomes part of the predictor when you call `fit`
again. These cases also need a new fit:

- a series whose last row is older than the predictor's own history,
- a series that ended under `keep_ended=True` and starts again.

With `max_gap`, both `update` and `predict_panel` fill late rows within that
limit. If the real value arrives after `update` filled it, treat it as a
corrected value. For a single model from `fit_regression`,
[`incremental_regression`](partial-updates.md) keeps late and new series, and
[`replace_history`](replace-history.md) keeps corrections.
