# Forecast with changing group membership in Polars

A shop can run a promotion on some days and charge full price on others.
Use `partition_by` to compare a forecast day with historical observations
that had the same promotion flag. Use `groupby` to limit those comparisons
to a region or other fixed group.

The example pools shops in each region and sums sales separately for each
promotion status. For every target day, the model uses the previous day's
total for the target day's status. At the second recursive step it computes
those totals from the first day's predictions.

```python
import polars as pl
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt


def shops(start, end):
    return pl.DataFrame(
        [
            {
                "unique_id": shop,
                "ds": day,
                "region": shop // 2,
                "promo": (shop + day) % 2,
                "known_at": day - 7,
                "y": float(10 + shop + day % 5 + (shop + day) % 2),
            }
            for shop in range(4)
            for day in range(start, end)
        ]
    )


regional = forecast.LagGroup(
    {1: [lt.Lag(1)]},
    groupby=["region"],
    partition_by=["promo"],
    time_agg="sum",
)
table = forecast.preprocess_polars(
    shops(0, 30),
    freq=1,
    strategy="recursive",
    horizon=3,
    lags=(1,),
    known=["promo"],
    group_lag_transforms=[regional],
)
model = table.fit({"ridge": Ridge()})
replay = table.fitted_values(model, steps=3)
assert replay["horizon"].max() == 3
model.update(shops(30, 31))
future = shops(31, 34).drop("region", "y")
predictions = model.predict(future)
assert predictions.height == 12
print(predictions)
```

## Choose observations for each feature

- Omit `groupby` to compare observations inside each shop. A
  `RollingMean(7, min_samples=1)` then averages matching observations
  from the last seven calendar steps, which may include fewer than seven
  matches.
- Use `groupby=[]` to combine matching shops across the whole panel.
  With a fixed grouping column such as `region`, each shop remains in
  its original region.
- Use `time_agg="sum"` or `"mean"` to reduce matching shops to one value
  per date. A pooled rolling window without this reduction weights each
  matching observation equally. Point lags across shops require a reduction.
- For direct forecasts the model looks up the target day's promotion at
  each lead. Its historical lag window ends relative to the original issue
  date at every lead.

## Availability and limits

Declare the numeric partition keys in `known` for every horizon. Set
`known_at` strictly before the issue time. Historical membership must be
known for every potentially contributing shop in the window. A hidden flag
could change the total even when it eventually turns out to differ from
the requested flag. All matching sales must also be available. Training
omits incomplete rows. Forecasting raises an error for insufficient
partition history, including unseen groups, instead of inventing zeros.

This path uses the same window calculations as
[grouped regression](grouped-regression.md) on columns extracted from Polars.
It retains the partition history and uses pandas for the reductions.
Custom `PolarsWindow` expressions require fixed groups. For features without
changing assignments, see [fixed groups in Polars](polars-groups.md).
