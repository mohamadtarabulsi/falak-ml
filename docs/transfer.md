# Forecast a selection of shops or a new shop

Fit a [global regression](global.md) once. Use `subset` to forecast only
some of the shops it knows. Use `transfer` to forecast new shops with the
same fitted weights. Each call returns a forecaster with its own history.

## Fit on two shops

In this example each shop publishes its promotion schedule in advance.
Floor area is numeric and region is a fixed label.

```python
import pandas as pd
from falak_ml import forecast


def shop(name, region, area, days):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(end="2026-01-31", periods=days),
            "y": [area / 10 + day % 7 for day in range(days)],
            "region": region,
            "area": area,
            "promo": [int(day % 5 == 0) for day in range(days)],
            "known_at": "2025-12-01",
        }
    )


sales = pd.concat([shop("A", "east", 90, 30), shop("B", "west", 70, 20)])
fitted = forecast.fit_regression(
    sales,
    horizon=3,
    known=["promo"],
    static=["area"],
    categorical=["region"],
)
```

## Choose which shops to forecast

Build the future table from the returned forecaster. For shop B, the
promotion begins on the second forecast day. The shop announced it on
January 30, before the February 1 forecast.

```python
selected = fitted.subset(["B"])
schedule = selected.make_future_dataframe().assign(
    promo=[0, 1, 0], known_at="2026-01-30"
)
print(selected.predict(future=schedule))
```

Supply a nonempty sequence of distinct active IDs. Rows follow sorted
text ID order, even for integer keys. The returned forecaster accepts
updates for just those IDs. Updating it leaves `fitted` unchanged.

## Forecast a new shop

Shop C has only seven observations, enough to fill the default lag and
rolling windows. Its own sales history supplies the lags and target
scale. Shop C uses the same regional encoding learned from A and B.

```python
new = fitted.transfer(shop("C", "east", 75, 7))
future = new.make_future_dataframe().assign(promo=0, known_at="2026-01-30")
print(new.predict(future=future))

observed = future.iloc[:1].assign(y=9, area=75, region="east")
new.update(observed)
assert new.origin == pd.Timestamp("2026-02-02")
assert fitted.origin == pd.Timestamp("2026-02-01")
```

- Use new IDs only. To advance an existing shop, call `update` on the
  original forecaster or a selection. Refit to learn from new sales.
- Provide consecutive observations at the original frequency. New shops
  may start on different dates but must end together. Their forecast
  origin must be on or after the source forecaster's origin.
- Include the same historical features used in fitting. Keep static
  values fixed within each ID and use labels from `fitted.categories`.
  If the model uses past covariates, include those in history and updates.
- Supply `known_at` for known features. Use `available_at` when sales
  arrive late. Both must precede the forecast origin. The future table
  needs only the selected keys, known features and their announcement times.
- Transfer needs enough released history to compute every lag and window.
  Evaluate it on held-out shops before using it for a different population.
