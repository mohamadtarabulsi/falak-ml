# Keep forecasting when an input is missing

A model that knows about promotions needs the promotion plan for every future
date. If the plan is late one morning, you still need a forecast. With
`missing_inputs="fallback"`, a `Predictor` also trains a backup model without
those inputs. It forecasts only the rows that lack one.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
days = pd.date_range("2025-01-01", periods=200)
promo = (rng.random(200) < 0.4).astype(float)
sales = 100 + 30 * promo + 10 * (days.day_of_week > 4) + rng.normal(0, 4, 200)
table = pd.DataFrame(
    {
        "ds": days,
        "y": sales,
        "promo": promo,
        "known_at": days - pd.Timedelta(14, "D"),
    }
)
history = table[:193]
plan = table[193:].drop(columns="y").reset_index(drop=True)
plan.loc[2, "promo"] = np.nan  # The plan for day 3 hasn't arrived.

model = forecast.Predictor(7, known=["promo"], missing_inputs="fallback")
model.fit(history, windows=12)
result = model.predict(plan)
result["promo"] = plan["promo"]
result["sales"] = sales[193:]
print(result[["ds", "promo", "prediction", "fallback", "sales"]].round(1))
```

```text
          ds  promo  prediction  fallback  sales
0 2025-07-13    1.0       141.0     False  143.2
1 2025-07-14    0.0        99.7     False   98.1
2 2025-07-15    NaN       115.2      True   99.2
3 2025-07-16    1.0       130.5     False  127.7
4 2025-07-17    0.0       100.7     False  102.1
5 2025-07-18    0.0        97.9     False  100.4
6 2025-07-19    0.0       109.5     False  116.4
```

- `fallback` marks the forecasts from the backup model. All the others come
  from the main model.
- An input counts as missing if the value is empty, the column or the whole
  row isn't there, or `known_at` is on or after the first forecast date.
  `model.predict()` without any plan uses the backup model for every row.
- `missing_inputs=["promo"]` covers only the inputs you name. The backup model
  keeps the others, and still stops with an error if one of those is missing.
- `predict_intervals` and `predict_quantiles` work the same way. The marked
  rows use the errors of the backup model, so their ranges are wider if it is
  worse. Set `calibration_windows` in `fit` for both.
- A row for a date before the forecast is an error, and so is a plan with later
  dates only. So the file of another week can't pass as a missing plan. A plan
  that goes on after the last forecast date is fine.

Without the option, `predict` stops and names the rows to fix:

```python
strict = forecast.Predictor(7, known=["promo"]).fit(history, windows=2)
try:
    strict.predict(plan)
except ValueError as error:
    print(error)
```

```text
promo requires finite numeric values, but 1 of 7 rows are blank. Fill them in,
or see docs/regression.md#fill-blanks-and-encode-labels-in-each-fold. Missing
or unreadable for series on 2025-07-15. Missing or published too late: promo in
1 of 7 future rows. Fill in the values, or create the predictor with
missing_inputs="fallback" to forecast such rows with a second model
```

## What does it cost?

Both models forecast the same past dates during `fit`. The report shows how
much worse the backup was, by days ahead.

```python
print(model.fallback_report())
```

```text
Without promo the error is 377.8% higher on 12 past forecast dates. The 95%
range is 352% to 403%.

horizon  error  backup_error  extra
    all   3.15            15   3.78
      1   2.58          14.4    4.6
      2   2.88          15.9   4.51
      3   2.82          18.1   5.42
      4   3.24          14.7   3.55
      5   3.74          12.9   2.45
      6   3.36          12.2   2.62
      7   3.43          17.1   3.98
```

The errors are mean absolute errors. The range allows for the luck of the
dates, with the method of
[compare_no_change](no-change.md#how-the-test-decides), and needs at least 8
dates. If the backup is as good as the main model, the
inputs aren't worth collecting.

## Running it every day

`update` accepts new rows whose input never arrived, and warns you. The main
model then uses the average input of that series, and the backup model doesn't
need it. `fit`, `update`, `refit_full` and `transfer` change both models or
neither. `save` stores both in one file. A `LivePredictor` built on such a
predictor marks its forecasts too.

## Is it better than a guess?

The usual shortcut is to fill the gap with an average value. We compared both
on public data. The numbers are errors relative to the same model with every
input in place, so 1.00 means that nothing was lost.

| Forecast, and what is missing | Backup model | Average filled in |
|---|---|---|
| Daily sales of 25 stores, promotions | 1.05 | 1.86 |
| The same, also opening days and school holidays | 1.64 | 3.25 |
| Daily power use of a region, temperature | 1.63 | 1.96 |
| Daily power use of 6 countries, temperature | 0.98 | 1.27 |
| Daily power price, wind and solar forecast | 2.33 | 2.42 |
| Daily sales of 25 products, promoted items | 1.02 | 1.06 |
| Weekly sales of 60 products, price and discount | 1.11 | 1.11 |
| Daily orders of 7 warehouses, holidays | 1.10 | 1.02 |

Each row covers four forecast dates of a week, the last one 14 dates and the
weekly one four dates of four weeks. The backup model wins clearly where the
input changes often and matters. The last row shows where it loses: a holiday
flag is 0 on almost every day, so 0 is right most of the time.

## What to watch out for

- For an input that almost always has the same value, fill in that value
  yourself and leave the option off.
- After a gap, later dates of the same series can depend on it, because some
  models feed their own forecasts into the next day. Those rows know their own
  inputs, so the main model forecasts them with the average input in the gap.
  They aren't marked. On the data above, their error was at most 3% higher
  than with a complete plan. The backup model's was up to 2.5 times as high.
- There is one backup model for all the inputs you name. If one of them is
  missing, it ignores the others too.
- Training takes about twice as long, and so does each forecast with a gap.
- `evaluate`, `predict_panel` and the other checks still need every input.
  `tune_predictor`, `tune_portfolio`, `adapt_predictor`, `refit_predictor`,
  `fit_quantiles` and `StaggeredPredictor` don't support the option and say so.
