# Check past forecasts against what happened

`check_forecasts` reads a file of old forecasts from any tool or person, and
tells you how good they were and what to fix first. Nothing is trained. It
needs a date, a forecast and an outcome for each row. The outcomes can be in
the same table or in a second one.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

random = np.random.default_rng(0)
months = pd.date_range("2023-01-01", periods=36, freq="MS")
sales, plans = [], []
for product, level in {"Chairs": 400, "Desks": 120, "Lamps": 900}.items():
    usual = level * (1 + 0.3 * np.sin(2 * np.pi * np.arange(36) / 12))
    sold = (usual * random.normal(1, 0.08, 36)).round()
    sales.append(pd.DataFrame({"Month": months, "SKU": product, "Sales": sold}))
    lean = 1.15 if product == "Lamps" else 1.0
    plan = pd.DataFrame({"Month": months, "SKU": product})
    plan["Forecast"] = (usual * lean).round(1)
    plan["Forecast date"] = months - pd.Timedelta(20, "D")
    plans.append(plan[12:])

check = forecast.check_forecasts(pd.concat(plans), pd.concat(sales))
print(check.report())
```

```text
Compared 72 forecasts of 3 items with what happened from 2024-01-01 to 2025-12-01. Targets lie 2 months after the last month that was over when the forecast was made.
An average forecast is off by 54.1. All errors add up to 11.5% of the actual total.

PASS         Made without knowing the outcome: Nothing suggests later knowledge.
PASS         Beats repeating the last known value: The errors are 44% smaller over 24 forecast dates.
FAIL         Beats repeating last year: The errors are 27% larger over 24 forecast dates.
             Next: Use the simple guess until the forecasts beat it.
FAIL         Neither too high nor too low on average: They are too high by 46.7 on average, 9.9% of the actual total, too steady to be luck.
             Next: Lower the forecasts, or find out why they lean one way.
PASS         Not getting worse over time: Errors show no clear change over time.

Half of the error comes from 1 of 3 items: Lamps (82%).
The worst month is 2025-04, with 9% of the error.

Note: In the forecasts, read 'Forecast date' as made, 'Month' as date, 'Forecast' as forecast, 'SKU' as item.
Note: In the actuals, read 'Month' as date, 'Sales' as actual, 'SKU' as item.
```

The planner in this example adds 15% to every lamp. The report finds the lean,
names the product behind most of the error, and shows that last year's sales
would have been a better plan.

## Use your own file

Pass file names instead of tables, as in
`forecast.check_forecasts("plans.csv", "sales.csv")`, and write the results
with `check.save("folder")`. From the command line, once with two tables and
once with one:

```sh
falak-ml check-forecasts plans.csv sales.csv
falak-ml check-forecasts plans.csv --date Week --forecast Plan --actual Sold
```

Columns are found by their usual names, such as Date, SKU, Forecast and
Actual. A Year and a Month in two columns are read together. The notes at the
end of the report say which column was read as what. Name a column yourself when
a note is wrong.

| Option | What it sets |
| --- | --- |
| `date`, `item` | The period and the thing that is forecast |
| `forecast`, `actual` | The forecast and the outcome |
| `made` | The date on which the forecast was made |
| `ahead` | Periods between forecast and target, if there is no such date |
| `model` | Who or what made the forecast |
| `lower`, `upper`, `level` | A range and the share of outcomes it should hold |
| `price` | The value of one unit, to rank errors by money |
| `combine` | How to turn daily actuals into one for each week or month |
| `freq` | What each date stands for: `"D"` for a day, `"W-MON"` for the week from a Monday, `"MS"` for a month. Only needed if an error asks for it |

Weekly forecasts can be checked against daily sales with `combine="sum"`, or
`--combine sum` in the command. The same option adds up sales that are split
further than the forecasts, for example by product.

- A week or month that the sales of an item cover only in part is left out, for
  example if one store reported late.
- A week or month between the first and the last sale of an item counts as zero
  if the file has no row for it, since most files list only what was sold.
- Rows of a total beside its parts, such as Total under the products, are used
  alone and not added to the parts.
- If all rows of several days are there twice, as after a second export, they
  count once. A few equal rows count as separate sales, and a note gives their
  number.
- A day, week or month that is not over yet is left out, and so is a value such
  as -999 that stands for a missing one.
- A last value far below all earlier ones stays, and the report asks about it. A
  week with two days of sales looks like that, and so does a real collapse.
- Names such as Week starting and Week ending say which seven days belong to a
  week. Without such a word, weeks named by a Friday, Saturday or Sunday end on
  that day, and the others start on theirs. A note shows the days of one week.

Notes at the end of the report say how often that happened. A total is never
compared with a single day: without `combine`, the check stops and says so.

To compare forecasters, name a `model` column or pass several columns, such as
`forecast=["Team", "System"]`. They are ranked on the targets that all of them
have, and the report says whether the lead of the first could be luck.

## What each line checks

- **Made without knowing the outcome.** Fails if forecasts are dated after
  their period, equal the outcome too often, are much closer than real
  forecasts usually get, or move with outcomes from after they were made.
- **Beats repeating the last known value, or last year.** For daily rows it is
  last week, for hourly ones yesterday. Only values that were known when the
  forecast was made count. The test is the one from
  [Check that a model beats no change](no-change.md).
- **Neither too high nor too low on average.** Fails if the forecasts lean one
  way, by more than 2% of the total and too steadily for luck.
- **Ranges hold as often as they claim.** Only appears if the file has ranges.
- **Not getting worse over time.** Compares the later half of the forecast
  dates with the earlier half, at equal distances.

Not checked means that the file has too few forecast dates to tell.

## Read the tables

`check.table` has one row per forecaster, `check.checks` one row per check, and
`check.failures` lists the failed ones. `check.by_item`, `check.by_month` and
`check.by_ahead` show where the error comes from, and `check.rows` holds every
forecast with its outcome and the simple guesses.

## What to watch out for

- **Include older outcomes.** Without them there is no last year to compare
  with.
- **Say when forecasts were made.** Otherwise each one counts as made one
  period before its target. If it was made earlier, the comparison is unfair to
  it. Set `made` or `ahead`.
- **Unsold is not unwanted.** If a product was sold out, its sales are lower
  than the demand, and a good forecast looks too high.
- **A pass is not proof.** A forecast that was changed a little after the fact
  can pass. Store forecasts when they are made.
