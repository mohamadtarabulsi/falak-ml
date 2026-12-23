# Send a forecast as an Excel file

`write_excel` writes a workbook that others can open without Python. Install the
extra first: `python -m pip install "falak-ml[excel]"`.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(0)
days = np.arange(120)
sales = pd.DataFrame(
    {
        "unique_id": "coffee",
        "ds": pd.date_range("2025-01-01", periods=120),
        "y": 100 + 20 * np.sin(2 * np.pi * days / 7) + rng.normal(0, 3, 120),
    }
)
models = {"weekly": forecast.seasonal(7), "naive": forecast.model("naive")}
predictor = forecast.Predictor(14).fit(sales, models, calibration_windows=4)
print(forecast.write_excel("coffee.xlsx", predictor))
```

It prints:

```text
coffee.xlsx
```

## What is in the file

| Sheet | Content |
| --- | --- |
| Summary | The total, its change against the periods before, how well past forecasts did, and a chart |
| Charts | The largest series, if there is more than one |
| Forecast | One row per series and date |
| By date | One row per series and one column per date |
| Accuracy by series, Accuracy by month | Errors of forecasts of past dates, next to those of repeating an old value |
| Choices | Settings and models, with the reason for each |
| Changes to the data | Repairs made by [`clean_data`](cleaning.md), if there were any |
| Chart data | The numbers behind the charts |

The charts are Excel's own, so you can edit them. Dates are real dates. A name
that starts with `=`, `+`, `-` or `@` stays text and never runs as a formula.
For a picture in Python instead, see [Plot a forecast](plot-forecast.md).

## Use a table instead of a predictor

Any table with `unique_id`, `ds` and `forecast` works, with `low` and `high` for
a range. Map other names with `columns`, and pass past rows for the charts:

`forecast.write_excel("plan.xlsx", table, past, columns={"sales": "forecast"})`

## What to watch out for

- An existing file of that name is replaced.
- The range needs a predictor that was fitted with `calibration_windows`.
- For a table, the range of the total adds up the ranges of all series. That is
  wider than needed, and the summary says so. The same holds for `auto` with a
  very short history.
- A sheet holds at most 1,048,576 rows. A larger forecast stops with an error.
