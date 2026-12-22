# Cover an entire forecast horizon

A warehouse may need enough stock for **every day** of a delivery cycle.
Checking one day at a time can hide how often at least one day falls outside
the band. Use `trajectory_scores` to count a forecast as covered only when all
its leads fall within their limits. Use `trajectory_intervals` to calibrate
for that event.

## Compare daily and whole-path coverage

Run this from the repository root with the forecasting dependencies installed.
The sample CSV contains two synthetic stores. Each issues a three-day forecast
every three days. The backtest supplies both the historical errors and the
forecasts to evaluate. Each band uses only earlier, fully published errors.

```python
from falak_ml import forecast
from falak_ml.forecast.trajectory import trajectory_intervals
from falak_ml.forecast.trajectory import trajectory_scores

run = forecast.run(
    "examples/daily.csv",
    {"weekly": forecast.seasonal(7)},
    horizon=3,
    windows=20,
    step=3,
    ensemble=False,
    select=False,
)
historical = trajectory_intervals(run.backtest, run.backtest, level=0.9)
print(trajectory_scores(run.backtest))
print(trajectory_scores(historical))
print(trajectory_scores(historical, by=("unique_id",), disjoint=True))

future = trajectory_intervals(run.backtest, run.future, level=0.9)
print(future[["unique_id", "ds", "lower", "upper", "n_calibration"]])
```

On these data the wider bands cover two more complete forecasts. Each method
scores 22 of the 40 forecasts. The first nine per store lack enough history
for a 90% band.

| Calibration | Days covered | Whole forecasts covered | Mean width per day |
| --- | ---: | ---: | ---: |
| Separate leads | 63 / 66 | 19 / 22 | 21.58 |
| Whole path | 65 / 66 | 21 / 22 | 24.45 |

## Calibrate from complete trajectories

One issue contains all leads for a single `(model, unique_id, origin)`.
For each issue take the maximum of the absolute errors divided by their
lead scales. Scales default to one. For each new origin, take only issues
of the same model and series whose **last** `available_at` is strictly
earlier. A label published at the origin is too late. Set `window` to keep
the most recently completed issues, breaking publication ties by origin.
The number retained is `n_calibration`.

With `n` scores, take the `ceil((n + 1) * level)`-th smallest as the radius.
Multiply by the lead scale, then subtract and add it to the point forecast.
When the rank exceeds `n`, both limits are missing. A short history for one
series does not force dropping other series.

All issues must use the same set of leads. For a sparse grid such as
`(1, 3, 7)`, coverage applies only to those three leads. A policy of
`horizon_scale=[1, 1, 2, 2, 2, 2, 3]` gives them widths in the ratio 1 to 2
to 3. Index scales by lead starting at one, even for skipped leads. Set
scales in advance or estimate them on a separate training period. Using
the evaluation errors to choose scales leaks outcomes into the forecast.

## Interpret the scores

- `n` counts issues. With `as_of` it counts only origins strictly before that
  cutoff. `n_released` also requires every outcome published before the cutoff.
- `n_intervals` counts released issues with both limits for every lead.
  `joint_coverage` counts a hit when every lead falls inside its inclusive
  limits. `marginal_coverage` averages individual hits across the same issues.
  `mean_width` averages upper minus lower across the same leads. All three
  are missing when no complete bands can be scored.
- Scores pool issues per model. Longer series contribute more issues. Group
  by `("unique_id",)`, `("origin",)` or both to inspect the breakdown.
  Compare methods on the same complete issues when their warm-up times differ.

Successive issues can share target dates. By default all issues count.
Set `disjoint=True` separately on calibration and scoring to retain the
earliest issue per model and series, then each issue whose first target
comes after the previous retained issue's last target. This excludes
overlapping spans even across gaps in sparse grids. Thinning calibration
keeps all output forecasts. Thinning scoring changes the sample counted.

The finite-sample rank gives at least nominal coverage for one new path
when the calibration and new path scores are exchangeable. Time dependence,
overlap, delayed releases, refitting and changing regimes can violate this
condition. Removing overlap alone does not establish exchangeability.
Check observed coverage over time. The level applies to one issue of one
series and does not promise simultaneous coverage across stores or origins.
