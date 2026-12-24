# Predict when something happens

Use `SurvivalPredictor` to ask when a customer will leave or a machine will
fail. Each row is one customer or machine. For many of them it hasn't happened
yet. They still tell you something: they lasted at least until today. Leaving
them out would make everything look shorter than it is, and calling today their
end would be wrong too. The models here use them for what they are.

```sh
python -m pip install "falak-ml[tables]"
```

This example makes 1,000 customers. Support calls make them leave earlier, a
yearly plan makes them stay, and `region` has no effect. `months` is the time
until they left or, if they haven't, the time so far.

```python
import numpy as np
import pandas as pd

from falak_ml import survival

rng = np.random.default_rng(0)
customers = pd.DataFrame({
    "calls": rng.poisson(2, 1000),
    "plan": rng.choice(["monthly", "yearly"], 1000),
    "region": rng.choice(["north", "south"], 1000),
})
yearly = customers["plan"] == "yearly"
stays = 30 * np.exp(0.8 * yearly - 0.3 * customers["calls"])
stays = stays * rng.weibull(1.3, 1000)
joined = rng.uniform(1, 48, 1000)  # Months since each customer joined.
customers["months"] = np.minimum(stays, joined).round(1)
customers["left"] = np.where(stays <= joined, "yes", "no")

predictor = survival.SurvivalPredictor("months", "left")
predictor.fit(customers, ["cox", "weibull", "log_normal"])
print(predictor.report())
```

```text
Predicts when 'left' happens. It happened in 551 of 1,000 rows and not yet in 449.
The best choice, weibull, beats giving every row the same curve: integrated Brier score 0.1590 against 0.2041, 22% less error.
Of two rows, it names the one where it happens first 70% of the time. Guessing gets 50%.
By 18 months, the riskiest fifth of the rows had a predicted chance of 87%, and it happened in 84%. For the safest fifth, it was 20% and 18%.
Scores come from 1,000 rows no model was trained on.
Curves were tested up to 37.3 months. The longest any row was watched is 47.6 months.

Biggest risk factors, by 18 months:
- calls: 79% at 4, 27% at 0
- plan: 67% at monthly, 35% at yearly
```

Pass a file name instead of a table to read CSV, Excel, Parquet or JSON.

## Predict

```python
new = pd.DataFrame({
    "calls": [0, 5], "plan": ["yearly", "monthly"], "region": "north"
})
print(predictor.predict_chances(new, times=[6, 12]).round(2))
print(predictor.predict_time(new)["in_words"].tolist())
```

```text
   6.0   12.0
0  0.04  0.09
1  0.65  0.92
['later than 47.6 months', 'about 4.4 months']
```

- `predict_chances` gives the chance that it has happened by each time since the
  start.
- `predict_time` gives the typical time, the median: of many such customers half
  leave before it. If that lies beyond the longest time in your data, you get
  "later than" instead of a guess.
- `curve` gives the chance that it hasn't happened yet over time, one column per
  row. `predictor.curve(new).plot()` draws it.

For rows still running, `remaining` gives the chance that it happens within the
next months, given that it hasn't so far. Rows in which it has happened are
empty.

```python
print(predictor.remaining(customers.head(4), [3]).round(2))
```

```text
    3.0
0  0.09
1  0.09
2   NaN
3   NaN
```

## Use dates instead of a duration

```python
survival.SurvivalPredictor(start="joined", end="left_on", as_of="2026-01-31")
```

Leave the end empty for rows in which it hasn't happened. `as_of` is the last
day that the file covers. Dates such as 25/04/2025 are read with the day first
if the column shows that. With dates, each model is tested on rows that started
later than those it was trained on.

## Models

`survival.models()` lists them. `fit(data, ["cox", "forest"])` picks some, and
`fit(data, {"mine": model})` adds your own: a scikit-learn classifier, or an
object with `fit(inputs, durations, events)` and
`predict_survival(inputs, times)`.

| Name | What it does | Compared by default |
| --- | --- | --- |
| `kaplan_meier` | The same curve for every row, the one to beat | always |
| `cox` | Each input multiplies a shared risk | yes |
| `weibull` | Each input stretches time, as with wear | yes |
| `log_normal` | Each input stretches time, and risk rises, then falls | yes |
| `log_logistic` | Like `log_normal` with more very late events | no |
| `forest` | Curves of similar rows, grouped by random trees | yes |
| `boosted` | Boosted trees that predict one period after another | yes |
| `lightgbm` | Like `boosted`, with LightGBM | if installed |
| `catboost`, `xgboost` | Like `boosted`, with those libraries | no |

`leaderboard()` ranks them by the integrated Brier score, the average squared
error of the chances over time. Lower is better. `concordance` is the share of
pairs put in the right order (Uno's version), where 0.5 is a guess.
`calibration()` compares predicted chances with how often it happened.

To test a finished predictor on rows that came in later, pass both to
[`checks.check_model`](check-a-model.md).

## What to watch out for

- **Columns filled in afterwards.** A reason for leaving, or a total that grows
  with time, gives the answer away. You get a `LeakageWarning`. Since version
  0.11 the report also names columns that only may have been filled in later,
  under "Check this before you use it". Leave such a column out with
  `roles={"reason": "ignored"}`, or with `--ignore reason` in the command.
- **Files that only list who was still there.** If recording began in 2023, those
  who left before are missing and the rest look too safe. Pass `entry` with the
  date or time at which each row came under observation.
- **Several ways to end.** If a machine can fail or be sold, use
  `CausePredictor("months", "reason")`. It gives the chance of each cause by each
  time. Treating a sale as "not yet failed" makes the chance of failure too high.
- **Stopping for a reason linked to the event.** All models assume that rows no
  longer watched are like those still watched. If sick patients drop out of the
  file, the chances are too low, and no score shows it.
- **Risk factors aren't causes.** They say what goes together with an early
  event, not what changes if you act.

## From the command line

```sh
falak-ml time-to-event customers.csv --duration months --event left --times 3,12
```

This writes the report, the tables, the model and `still_running.csv`, with the
chances from now on, to a new folder.
