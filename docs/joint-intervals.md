# Cover a whole forecast window

One bike station can have modest daily errors and still miss at least one day
most weeks. When a plan must work for *every* day and group, measure coverage
of the complete vector. `calibrate_joint_intervals` uses archived upper and
lower bounds and their eventual outcomes. It returns a simultaneous band and
empirical sample paths for each issue.

## A held-out bike rental example

Install the `statsforecast` extra. Download the [UCI bike data](daily-benchmark.md#reproduce-the-comparison)
to `/tmp/bike-validation.zip` using the command in the benchmark. This example
predicts two groups across a week from their own weekly seasonal baselines.
A two-day reporting lag applies to both. The first 40 weekly issues supply the
calibration archive. The final 20 supply the holdout.

```python
from zipfile import ZipFile

import pandas as pd
from statsforecast.models import SeasonalNaive

from falak_ml import forecast

with ZipFile("/tmp/bike-validation.zip") as archive:
    with archive.open("day.csv") as source:
        days = pd.read_csv(source, parse_dates=["dteday"])
rides = days.rename(columns={"dteday": "ds"}).melt(
    id_vars=["ds"], value_vars=["casual", "registered"],
    var_name="unique_id", value_name="y",
)
rides["available_at"] = rides.ds + pd.Timedelta(days=2)
weekly = forecast.statsforecast_quantiles(
    SeasonalNaive(season_length=7), quantiles=(0.1, 0.9)
)
raw = forecast.probabilistic(
    rides, {"weekly": weekly}, horizon=7, windows=60, step=7,
)
split = sorted(raw.origin.unique())[-20]
result = forecast.calibrate_joint_intervals(
    raw[raw.origin < split], raw[raw.origin >= split],
    level=0.8, num_samples=100, seed=7,
)
print(result.scores().round(3).to_string(index=False))
```

Observed on the locked environment, with each week counting once.

| Method | Whole weeks covered | Daily group coverage | Mean interval width in rides |
| --- | ---: | ---: | ---: |
| Raw seasonal bounds | 2 of 20 | 78.6% | 2,070.35 |
| Simultaneous bands | 12 of 20 | 96.1% | 5,182.93 |

The wider bands still missed the 80% joint target. Twenty weeks give a coarse
estimate, and a change in demand or error dependence can invalidate the
historical calibration. The empirical paths scored 2,994.53 on energy and
232.37 on variogram across the 14 coordinates. Compare those scores against
another set of paths on exactly these weeks, with lower values preferred.
The raw endpoints alone do not define a path distribution.

## How the calibration works

* Each issue supplies one vector covering every series and lead. For level
  `p`, supply quantiles `(1-p)/2` and `(1+p)/2`. Each component's center is
  the midpoint of its endpoints. Its scale is the half-width. Set `min_scale`
  in target units when the raw endpoints can coincide.
* For each completed issue, subtract the center from each actual and divide
  by its scale. Keep the entire signed vector. Use its largest absolute entry
  as that issue's score. At prediction time, take the score of rank
  `ceil((n + 1) * p)` among the `n` eligible issues and multiply each new
  scale by this factor. The resulting band may widen or narrow. The usual
  finite-sample rank argument relies on exchangeability of whole scores.
  Time dependence, drift and selective delays can break that condition.
* Each sample draws one archived vector, rescales it to today's widths and
  adds today's centers. Full cycles through the archive plus a random subset
  balance representation. Inspect `result.paths.source_origin` to trace a
  sample. These paths preserve observed patterns across series and dates.
  The band factor applies only to the endpoints. Sampling never multiplies
  residuals by the factor a second time. For bounded or count outcomes,
  empirical paths can cross natural boundaries.
* An issue becomes eligible only after **all** its outcomes are available
  strictly before the new origin. The full per-series `bridge` pattern must
  match when supplied. Here 39 issues qualify at the first holdout origin
  and 40 at each later one. Later holdout outcomes never enter the archive.
  The underlying forecast models still refit using observations released by
  each issue time.

## Replay and live use

Omit `targets` to replay a single history as it was released. Set `stride`
to space selected issues counting backward in release order. Set `window`
to cap the retained count after spacing. In `result.bands`, inspect
`n_calibration`, `calibration_end`, `calibrated` and `factor`. Until the
requested rank and `min_count` are available, the raw endpoints remain in
place and the issue receives no paths.

For live use, pass later forecasts without `actual` or `available_at` as
the second argument. Require the same series and leads across all origins.
With observed targets, `result.scores(as_of=...)` evaluates both sets of
bands on the same released, calibrated issues. The output records their
count in `n`, excluded unreleased issues in `n_pending` and released issues
with insufficient history in `n_cold`. For separate adjustment of each
marginal quantile see [rolling recalibration](recalibration.md).
