# Find out whether your data can be forecast

`can_predict` tells you before any training how much a forecast can gain over
repeating the last value or the last season, and which series are not worth a
model.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(0)
days = np.arange(300)
week = 30 * np.sin(2 * np.pi * days / 7)
sales = pd.DataFrame(
    {
        "unique_id": np.repeat(["bread", "coffee", "lost umbrellas"], 300),
        "ds": np.tile(pd.date_range("2025-01-01", periods=300), 3),
        "y": np.concatenate(
            [
                100 + week + rng.normal(0, 12, 300),
                200 + 2 * week + rng.normal(0, 25, 300),
                50 + rng.normal(0, 10, 300),
            ]
        ),
    }
)
found = forecast.can_predict(sales, horizon=14, times=False)
print(found)
```

It prints:

```text
Yes, probably 15 to 35% better than repeating last week.
1 of 3 series looks like noise. Use its average, no model will do better: lost umbrellas.
Based on 3 series and 8 past dates.
With less than two years of history, no method can learn how the time of year matters.
```

`found.table` holds one row per series: its verdict, the likely gain, the
simple rule it was compared with, and the rows still missing.

## How to read the verdict

| Verdict | Meaning | What to do |
| --- | --- | --- |
| yes | The gain over the simple rule is probably above 5% | [Fit a predictor](predictor.md) |
| maybe | There may be a gain, and there may be none | Fit one and compare it with the simple rule |
| hard to beat | Repeating the old value does about as well | Repeat the old value, or add [known inputs](forecast-exogenous.md) |
| noise | The past says nothing about the next value | Use the average |
| too short | There are too few rows for three tests | Collect the number of rows it names |
| constant | The value never changes | Repeat it |

## How it works

A few quick methods, among them averages, the Theta method and a linear model,
forecast three to eight past dates of up to 50 series. For each date the method
that did best on the other dates counts. Its error is compared with that of the
better simple rule. A Ljung-Box test, which looks for links between a value and
earlier ones, finds the series that look like noise.

## See how long training will take

Leave out `times=False` and the report also estimates how long
[automatic mode](auto.md) takes on this computer with each quality. It times
the models on small parts of your data, which takes from a few seconds to half
a minute. `found.times` also has the times of `Predictor.fit` for each preset.

## From the command line

`falak-ml can-predict sales.csv --horizon 28` prints the same report and writes
it to the new folder `sales-can-predict`. The columns are found as in
[automatic mode](auto.md), and the report says which one was read as what. Name
them yourself with `--date`, `--target` and `--series`. The horizon can also be
a time, such as `--horizon "4 weeks"`.

## What to watch out for

- The answer is an estimate from a few past dates. A sudden change in the
  future is not in it.
- Inputs that you know ahead can make a forecast better than shown. Name them
  with `known=["price"]`.
- Training times are rough and leave out downloaded models. On nine public
  datasets the estimates for `medium_quality` and `high_quality` were 0.8 to
  1.8 times the processor time that training took. A busy computer makes both the estimate and the training
  slower.
