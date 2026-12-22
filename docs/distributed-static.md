# Use fixed series attributes on Dask

A shared model can learn from attributes such as a store's original floor
area. Use `static` only for numeric values known before the first observation
of each series. Repeat them on every history row, including rows provided
during updates. Falak verifies that each value is finite and constant within
its series and checks it against the saved value on refresh.

Static columns have no release dates. A final customer count copied back
over the entire history would leak information. Use `known` with `known_at`
for scheduled inputs such as promotions, and `available_at` to record when
each observed target arrived. A release equal to the forecast origin is
too late to use.

## Train, predict and refresh

Run `python -m pip install "falak-ml[pooled]"` and run this file as a Python
script. Two Dask workers prepare the training rows. The client receives the
fitted model and the small result table.

```python
import dask.dataframe as dd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor
import numpy as np
import pandas as pd

from falak_ml.forecast import distributed_model, fit_distributed_frame


def main():
    day = np.tile(np.arange(56), 2)
    area = np.repeat([80, 240], 56)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(day, unit="D")
    panel = pd.DataFrame(
        {
            "unique_id": np.repeat(["north", "south"], 56),
            "ds": dates,
            "area": area,
            "promo": (day % 5 == 0).astype(int),
            "known_at": dates - pd.Timedelta(5, "D"),
            "available_at": dates + pd.Timedelta(12, "h"),
            "y": area / 4 + day % 7 + 10 * (day % 5 == 0),
        }
    )
    history = dd.from_pandas(panel[day < 50], npartitions=4)
    arrivals = dd.from_pandas(panel[day >= 50], npartitions=2)
    with Client(n_workers=2, threads_per_worker=1, processes=True) as client:
        model = distributed_model(
            client,
            estimator=DaskLGBMRegressor(n_estimators=8, verbosity=-1),
            partitions=2,
        )
        fitted = fit_distributed_frame(
            history, model, static=["area"], known=["promo"], horizon=2
        )
        future = fitted.make_future_dataframe()
        future["promo"] = 1
        future["known_at"] = fitted.origin - pd.Timedelta(1, "D")
        predictions = fitted.predict_dask(
            future=dd.from_pandas(future, npartitions=2)
        )
        print(predictions.compute())
        refreshed = fitted.refresh_dask(arrivals, model)
        assert refreshed.origin == fitted.origin + pd.Timedelta(6, "D")


if __name__ == "__main__":
    main()
```

The fitted model retains the original area, so the future table needs only
the keys, scheduled values and their release times. A genuine change to a
store's area needs a time-varying input. To correct an error in a static
value, train again from corrected histories.

## Validate the same inputs

Pass the same `static` and `known` columns to `distributed_backtest`,
`distributed_backtest_frame` or `tune_distributed_frame`. The workers check
that each static column is constant before creating any folds. Correcting
a static value invalidates saved trial scores. These columns also work
with `preprocess_distributed`, `fit_distributed` and
`fit_distributed_snapshot`. Use distinct names for static inputs,
scheduled inputs and sample weights.
