# Prepare a training panel

Use `prepare_history` before fitting to check the calendar and record
which series qualify for training. **Split off future and evaluation rows
first.** The length filter uses everything you pass in, so applying it
before a backtest could select series using information from later folds.

```python
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.history import prepare_history

daily = pd.DataFrame({
    "unique_id": "central",
    "ds": pd.date_range("2025-01-01", periods=120),
    "y": [10 + day % 7 for day in range(120)],
})
north = daily.iloc[14:].assign(unique_id="north")
new = daily.iloc[-8:].assign(unique_id="new")
raw = pd.concat([daily, north, new])

ready = prepare_history(raw, min_history=42)
print(ready.report)
predictor = forecast.Predictor(horizon=2, freq=ready.freq).fit(ready.data)
print(predictor.predict())
```

The report covers all three stores. `central` and `north` retain their
different start dates. `new` has eight observations and appears as
`too_short`. All retained series need the same last date and a gap-free
calendar. A minimum of 42 periods is a choice for this example. The
[forecast models and validation windows](predictor.md) can impose
additional history requirements.

Pass a data frame or a supported input file. Without
`unique_id`, the series is named `series`. Keys are sorted, IDs become
strings and timestamps are normalized to UTC. If you omit `freq`,
pandas infers a candidate from the longest series with at least three
observations. Supply `freq` explicitly if a sparse sample might appear
regular on a coarser grid.

Targets must be complete. Set `trim_leading=True` to discard missing
targets before the first observation of each series. An entirely blank
series then appears as `empty`. Interior and trailing blanks always fail.
Extra columns stay attached to their rows. Specify their roles at fit
time so the model can validate their values and release times.

## Discover historical inputs

When a table has many observed signals, pass its training rows to
`Predictor.from_history` and review the column assignments before fitting.
Declare planned inputs with `known` and provide their publication times in
`known_at`. The example uses a promotion schedule published in December.

```python
published = pd.Timestamp("2024-12-01")
sales = daily.assign(
    visitors=[100 + day % 5 for day in range(len(daily))],
    offer=[day % 3 for day in range(len(daily))],
    known_at=published,
    note="internal",
)
model = forecast.Predictor.from_history(
    sales, 2, known=("offer",), ignore=("note",)
)
assert model.input_schema["past"] == ("visitors",)
model.fit(sales, {"ridge": forecast.regression(strategy="stacked")}, windows=2)
future = model.make_future_dataframe().assign(offer=[0, 1], known_at=published)
assert len(model.predict(future)) == 2
```

Falak keeps the panel keys, target, release timestamps and declared
`known`, `static`, `categorical` and `sample_weight` columns out of the past
inputs. Use `ignore` for unrelated columns, including numeric identifiers.
Each remaining column becomes a past input in table order. Its values
must be finite numbers available when the target becomes available.
A constant column stays a past input unless you declare it static.
For explicit control over every past input, use `Predictor(past=..., ...)`.

The returned predictor is unfitted. You can also use it with
[`fit_quantiles`](predictor-quantiles.md) when series start on different dates
and share a cutoff. Pass only observed history to `from_history` and add
any required blank-target rows when calling `fit_quantiles`. Discovery
runs once. Later updates and reloaded point predictors use the
original column assignments.

## Aggregate complete periods

```python
hourly = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=72, freq="h"),
    "y": [1] * 72,
})
hourly["available_at"] = hourly.ds
hourly.loc[0, "available_at"] = pd.Timestamp("2025-01-02 04:00")
totals = prepare_history(hourly, freq="h", to="D")
assert totals.data.y.tolist() == [24, 24, 24]
assert totals.data.available_at.iloc[0] == pd.Timestamp("2025-01-02 04:00")
```

The output includes the latest source release in each bin, even with
`method="first"` or `"last"`. The other choices are `"sum"` (default),
`"mean"`, `"min"` and `"max"`. Without `available_at`, source observations
become available one nanosecond before the next source period.
`min_history` counts aggregated periods. A late release can still make a
particular validation or forecast origin unusable.

Only target columns can be aggregated. Supply complete nested periods
on the UTC calendar and join any covariates and their release times
after aggregation. For other time zones or explicit boundary trimming,
use [resampling](resampling.md) first.
