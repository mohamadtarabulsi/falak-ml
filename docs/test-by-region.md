# Test by region, or measure a change in one place

Sometimes you can't choose who sees a change, only where it happens: an ad on
local radio, a new store layout, a price in one state. Use `plan_region_test`
to pick the regions before you start, and `event_effect` to measure what
happened, in a planned test or after any event with a known date.

Both read a table or a file with one row per place and day: `unique_id` for the
place, `ds` for the date and `y` for the value. Other column names and lists of
single orders work too. The report then says which columns it used. This example
makes 12 cities whose sales share a weekly cycle and a slow common wave.

```python
import numpy as np
import pandas as pd

from falak_ml import effects

rng = np.random.default_rng(0)
days = pd.date_range("2025-01-01", periods=240)
common = 5 * np.sin(np.arange(240) / 25) + 4 * (days.day_of_week >= 5)
wave = rng.normal(size=240).cumsum()
sales = pd.concat([
    pd.DataFrame({
        "unique_id": f"city {place:02}",
        "ds": days,
        "y": 100 + 5 * place + common + place / 6 * wave
        + rng.normal(0, 3, 240),
    })
    for place in range(12)
])
```

## Plan the test

Say you can run a campaign for 14 days and want to find it if sales rise by 3%.

```python
plan = effects.plan_region_test(sales, days=14, effect=0.03)
print(plan.report())
```

```text
Treat city 10 for 14 days and leave the other 11 regions as they are. The treated ones make up 9.93% of the total.
In 24 past windows without a test, that comparison was off by 0.9% on average.
A true effect of 3% would be found in about 94% of such tests.
The smallest effect that is found in 80% of such tests is 2.36%.

Next: start the test, then call event_effect with unit=['city 10'] and the start date.

Watch out:
- The rehearsal assumes that the test period is as calm as the past ones.
- Don't change prices or campaigns in the other regions, and don't stop early because the result looks good.
```

The test is rehearsed on past dates, when nothing happened. Half of those dates
choose the regions and the other half say how large the errors are, so the
promise isn't flattered by the choice. `plan.table()` compares treating one
region, two and so on.

- Leave out `effect` to see the smallest effect such a test finds.
- `regions=2` fixes the number, `include=["city 03"]` forces a region in and
  `exclude=["city 07"]` keeps one out on both sides.
- Leave `plan.keep` alone until the test ends: no campaign, no price change.

## Measure what happened

The campaign ran in the chosen cities for the last 14 days and raised sales by
5. The other cities show what would have happened without it.

```python
start = days[-14]
ran = sales["unique_id"].isin(plan.treat) & (sales["ds"] >= start)
result = effects.event_effect(sales.assign(y=sales["y"] + 5 * ran),
                              plan.treat, start)
print(result.report())
print(result.leaderboard().round(2).to_string(index=False))
```

```text
The event raised city 10 by 4.5 per period, or 2.91% (90% range 1.59 to 7.41).
Comparing before and after alone would say -0.765.

Without the event: A mix of other places that moved like it before, moved to its level.
Test with events that never happened, 11 at places without the event and 20 at earlier dates: 1 of 31 looked as large as this one.
Most weight went to city 11 (17%), city 08 (14%) and city 09 (14%).

Watch out:
- Anything else that changed at the same time and place counts as part of the event.
- The other places must not feel the event. Leave out neighbors whose customers may have moved.
            model  effect   low  high  error  used
    synthetic_did    4.50  1.59  7.41   0.27  True
        augmented    4.48  1.49  7.47   0.28 False
synthetic_control    5.62  2.68  8.56   0.44 False
      same_change    2.79 -3.27  8.85   0.61 False
     before_after   -0.77 -9.08  7.55   0.86 False
         forecast    0.85 -6.93  8.63   0.86 False
```

`result.effect` is the average change per day and place and `result.total` adds
it up. `result.table()` lists actual and expected values by date and
`result.weights()` shows how much each comparison city counts.

Every model is tried on places and dates where nothing happened. The one with
the smallest `error` there gives the answer, and its errors there give the
range.

- If the event reached places at different times, pass
  `{"city 03": "2025-08-01", "city 05": "2025-08-10"}` as the unit.
- `exclude=["city 07"]` leaves out a neighbor that felt the event too.
- `end="2025-08-20"` stops measuring at that date.

## No other places to compare with

A single series, such as your website, is continued from its own past and
compared with what came. Here the true change is 10.

```python
alone = sales[sales["unique_id"] == "city 03"].copy()
alone.loc[alone["ds"] >= start, "y"] += 10
print(effects.event_effect(alone, "city 03", start).report())
```

```text
The event raised city 03 by 6.11 per period, or 5.04% (90% range 2.05 to 10.2).

Without the event: The average of the same number of periods before.
Test with events that never happened, 20 at earlier dates: 0 of 20 looked as large as this one.
No model beat the plain average before the event on those tests.

Watch out:
- Anything else that changed at the same time and place counts as part of the event.
- There were no other places to compare with, so a change that hit everyone looks like an effect.
```

The answer is off by 4 and the range is wide, because this city drifts and
nothing shows where it was heading. Other places help more than a longer past.

## How far to trust the range

We added a 5% change to made-up data, 200 times per line, and counted how often
the 90% range held it.

| Data | Range held the truth | Usual error, as a share of the change |
| --- | --- | --- |
| 14 other places, days | 95% | 15% |
| 14 other places, weeks | 95% | 19% |
| 14 other places of very different size | 94% | 17% |
| 4 other places | 89% | 29% |
| No other place, calm weekly cycle | 92% | 13% |
| No other place, sales that drift | 93% | 50% |

In 100 rehearsed tests, an effect of the smallest size that the plan promised to
find in 80% of tests was found in 92%. Without any effect, 6% looked like one.

The made-up places never felt each other's events. In real data, a neighbor that
wins or loses customers through the event makes the answer wrong, so leave such
places out.

## Models to pick from

Pass names with `models=["synthetic_control"]`.

| Name | What would have happened without the event |
| --- | --- |
| `before_after` | The average of the time before |
| `same_change` | The average change of the other places (difference in differences) |
| `synthetic_control` | A mix of other places that matches the level before |
| `synthetic_did` | A mix by shape, with weights on dates too |
| `augmented` | Synthetic control corrected by ridge regression |
| `forecast` | The series continued with the Theta method |
| `forecast_yearly` | Trend and yearly cycle continued, needs two years |

`models={"mine": model}` continues the series with any Falak forecast model,
such as `forecast.seasonal(7)`.

## From the command line

```sh
falak-ml effect sales.csv --days 28 --size 0.05
falak-ml effect sales.csv --unit Austin Boston --start 2025-06-01
```

The first line plans a test of 28 days that should find a change of 5%. The
second measures a change that began on June 1 in two places.
