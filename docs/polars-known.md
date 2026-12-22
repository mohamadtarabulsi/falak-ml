# Choose Polars covariates by forecast lead

A promotion schedule can be known a week ahead while stock estimates
arrive the previous evening. Select only the columns you will be able
to supply at each lead. The same selection applies during training,
rolling validation and prediction.

```python
import polars as pl
from falak_ml import forecast

history = pl.DataFrame({
    "ds": range(30),
    "y": [10 + i % 7 for i in range(30)],
    "stock": [20 - i % 5 for i in range(30)],
    "known_at": range(-1, 29),
})
settings = dict(
    freq=1, horizon=[1, 7], known=["stock"], known_by_horizon={7: []}
)
scores = forecast.polars_cv(history, windows=2, **settings)
model = forecast.fit_polars(history, **settings)
plan = pl.DataFrame({
    "ds": [30, 36], "stock": [19, None], "known_at": [29, None]
})
print(model.get_missing_future(plan.head(1)))  # Missing ds=36
assert model.get_missing_future(plan).is_empty()
print(model.predict(plan))
```

Use `known_by_horizon` with direct or stacked fits. Each key is a
one-based lead from the forecast origin, including any validation gap.
Unlisted leads use every column in `known`. A listed lead can use a
subset or an empty list. Recursive fits reuse the same inputs each step.
Use `model.make_future_dataframe()` to inspect the required keys.
Sparse direct fits may need intervening dates to invert differences.

`get_missing_future` checks the expected series and date keys. It accepts
Polars frames, lazy frames, CSV and Parquet. Duplicate keys raise an error.
Extra keys do not count as missing. Prediction additionally requires the
exact grid, all declared columns, and a release time strictly before the
initial forecast origin for every row with active covariates. Supply
`known_at` as the latest release of the active fields on that row.

Inactive inputs may be null and are masked to zero before callbacks and
estimation. This keeps the feature layout stable. A lead with no active
fields can also have null `known_at`. During training, a row missing an
active input or its timely release is omitted for that lead. During
prediction it raises an error. Saved models keep the selection.
