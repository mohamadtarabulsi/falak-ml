# Change the forecast horizon after fitting in Polars

A recursive model learns a single step. Use the same fit for a short update
and a longer planning run. The fitted horizon stays the default. To return
just a few leads, pass an increasing sequence of positive integers.

```python
import polars as pl

from falak_ml import forecast

history = pl.DataFrame(
    {
        "ds": range(60),
        "y": [50 + day // 7 + (day % 7) for day in range(60)],
        "promotion": [int(day % 7 == 4) for day in range(60)],
        "known_at": range(-14, 46),
    }
)
model = forecast.fit_polars(
    history, freq=1, horizon=2, strategy="recursive", known=["promotion"]
)
leads = [1, 7, 14]
keys = model.make_future_dataframe(horizon=leads)
assert keys.height == 14
plan = keys.with_columns(
    promotion=((pl.col("ds") % 7) == 4).cast(pl.Int64),
    known_at=59,
)
missing = model.get_missing_future(plan.head(10), horizon=leads)
assert missing["ds"].to_list() == [70, 71, 72, 73]
result = model.predict(plan, horizon=leads)
assert result["ds"].to_list() == [60, 66, 73]
assert model.predict(plan.head(2)).height == 2
print(result)
```

Each lead counts periods from the forecast origin, starting at one.
The three methods accept the same `horizon=` argument.

| Strategy | Integer such as `4` | Sequence such as `[2, 4]` |
| --- | --- | --- |
| Recursive | Every lead through four, including extensions | Return only leads two and four |
| Direct or stacked | All fitted output leads through four, within the fitted horizon | Only the listed leads, each fitted for output |

Direct and stacked models reject an empty selection or a request beyond
the fitted horizon. To train new leads, fit again. For example, a direct
fit with `horizon=[2, 5]` can predict with `horizon=4` to return lead two.
A request for `horizon=[4]` would require a model for lead four.

Recursive forecasts and models with target differences need intermediate
dates for feedback or inversion. Prediction hooks also run on those
intermediate steps. Use `make_future_dataframe` to get the exact required
dates. When extending a recursive forecast with known covariates, supply a
complete plan for the extended grid. Each consumed value must be known
strictly before the original forecast origin. Shorter forecasts can reuse
the matching rows from a plan included in the fit.

For [independent arrivals](polars-partial.md), pass the same `ids=` and
`horizon=` to all three methods. Each series keeps its own origin.
