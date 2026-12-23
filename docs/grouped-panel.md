# Forecast a table keyed by store and product

Use `forecast.read_grouped` for one row per business key and date. Each key
gets its own observation window. Two keys such as `("a-b", "c")` and
`("a", "b-c")` stay distinct even though joining them with a dash would give
both the same ID.

This example forecasts sales for two products. Returns arrive later than
sales. Each product has its own final sale date and two future rows with a
promotional schedule published in advance.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def orders(shop, sku, region, count, base):
    days = pd.date_range("2025-01-01", periods=count + 2)
    units = np.r_[base + np.arange(count), np.nan, np.nan]
    return pd.DataFrame(
        {
            "shop": shop,
            "sku": sku,
            "region": region,
            "day": days,
            "units": units,
            "returns": np.floor(units / 10),
            "sold_at": (days + pd.Timedelta(12, "h")).where(~np.isnan(units)),
            "closed_at": (days + pd.Timedelta(2, "D")).where(~np.isnan(units)),
            "promotion": (days.day_of_week == 1).astype(int),
            "known_at": "2024-12-15",
        }
    )


rows = pd.concat(
    [orders("a-b", "c", "north", 25, 10), orders("a", "b-c", "west", 30, 100)]
)
grouped = forecast.read_grouped(
    rows,
    groups=["shop", "sku"],
    targets=["units", "returns"],
    time="day",
    freq="D",
    static=["region"],
    releases={"units": "sold_at", "returns": "closed_at"},
    known=["promotion"],
)
assert grouped.series(("a-b", "c")).shape == (25, 2, 1)
assert grouped.series(("a", "b-c")).shape == (30, 2, 1)

result = forecast.run_independent(
    grouped.frame("units"),
    models={"last": forecast.seasonal(1)},
    horizon=2,
    windows=12,
    step=1,
    level=0.8,
    freq=grouped.freq,
    known=grouped.known,
)
future = grouped.restore(result.future)
history = grouped.restore(result.backtest)
last = future[future["model"] == "last"]
print(last[["shop", "sku", "ds", "prediction"]].to_string(index=False))
assert last.groupby(["shop", "sku"])["prediction"].first().to_dict() == {
    ("a-b", "c"): 34,
    ("a", "b-c"): 129,
}
```

The last-value baseline repeats the most recently published sale. It ignores
the promotion feature. The runner still checks that the promotion schedule
was published strictly before each forecast origin. To forecast returns
instead, pass `grouped.frame("returns")`. The runner then uses `closed_at`
and bridges the delay before the first scored date.

## Use your own table

- Replace `rows` with a DataFrame, CSV path or [supported columnar
  input](input.md). CSV keys are text, preserving codes like `001` and `NA`.
  Keep key types and group column order consistent between batches.
- Each grouping field must contain either integers or nonempty strings.
  Grouping and static fields become [component metadata](components.md).
  Choose names distinct from standard fields such as `unique_id` and `ds`.
  Static values must remain constant within a group, including future rows.
- All groups use the same frequency. Their start and end dates may differ.
  Within a group, all targets need the same observed dates on a regular
  calendar. Handle [internal gaps](calendar-gaps.md) before importing.
  Leave every target blank on future rows.
- Supply `releases="published"` to share a publication column across targets.
  By default the importer uses `available_at` when present and otherwise
  assumes release one nanosecond before the next period. Timestamps use UTC.
  Pass numeric scheduled columns in `known` and put the time when all values
  on a row were available in `known_at`.

## Choose the representation

`grouped.keys` lists tuples in group column order. Use a one-element tuple
like `("001",)` for a single field. `grouped.series(key)` returns observed
targets and publication times as a multivariate Components object.

`grouped.frame(target)` returns one model input across all groups. Other
targets and key fields stay out of the predictors. Set `include_static=True`
to append fixed attributes when using an estimator that accepts them.
`grouped.mapping` links the generated IDs to the original fields. Use
`grouped.restore(...)` on any forecast table with those IDs. It preserves row
order and the index, rejects unknown IDs, and checks for column collisions.
