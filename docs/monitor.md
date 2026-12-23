# Detect unusual observations as they arrive

Use `fit_anomaly_monitor` to learn the ordinary forecast errors of several
related series. Each alert refers to the **whole group**. To investigate a
flag, inspect the signed error of each component on the same date.

## Replay a forecast as of each release

This example plants a single demand spike in one of two daily series. A weekly
forecast also makes a large error a week later when it repeats the spike.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import fit_anomaly_monitor, seasonal

days = pd.date_range("2026-01-01", periods=90)
panel = pd.DataFrame({
    "unique_id": np.repeat(["north", "south"], len(days)),
    "ds": np.tile(days, 2),
})
panel["y"] = 100 + panel.ds.dt.day_of_week + 20 * (panel.unique_id == "north")
panel["available_at"] = panel.ds + pd.Timedelta(18, "h")
spike = (panel.unique_id == "south") & (panel.ds == days[75])
panel.loc[spike, "y"] += 80

monitor = fit_anomaly_monitor(
    panel[panel.ds < days[70]],
    as_of=days[70],
    model=seasonal(7),
    windows=50,
    calibration=20,
    alpha=0.05,
)
checks = monitor.score(panel, as_of=days[89])
alerts = checks.loc[checks.is_anomaly, ["ds", "p_value"]]
assert alerts.ds.tolist() == [days[75], days[82]]
errors = monitor.residuals(panel, as_of=days[89])
print(errors.loc[errors.ds.isin(alerts.ds), ["ds", "unique_id", "residual"]])
```

Supply a CSV or a long DataFrame on a regular, aligned grid. Include the
original history when scoring. Revisions to inputs already published before
the fit cutoff require a new fit. A late label may change before publication.
Each origin uses only the continuous history released strictly before it.
Pass `known=["holiday"]` with a `known_at` column for a forecast recipe that
uses future covariates. Keep the recipe deterministic and fit it only on the
history it receives. A callback that reads future data from elsewhere can
invalidate this evaluation.

- `windows` counts target dates replayed immediately before the fit cutoff.
  `horizon` picks one lead at each daily or other calendar step.
- `window` gives the trailing length in dates of a single anomaly observation.
  An unreleased component anywhere in this window makes the decision missing.
  `residuals` returns individual errors as each component becomes available.
- `calibration` reserves the final complete windows to rank new scores.
  Training ends before the first forecast used in that reserve. Increase
  `windows` for long release delays, horizons or detector windows.
- The detector stays fixed while the underlying forecast updates at each
  origin. The smallest possible tail probability is
  `1 / (calibration + 1)`. Overlapping windows and serial dependence can
  change the realized alert rate. Evaluate on a later labeled period.
- Pass a scoring `as_of` for a live decision. Omitting it assumes every
  recorded outcome has been released and gives retrospective scores.

## Replace forecasts with a filter

The filter receives a wide frame with one column per series. Unreleased
history and all requested future dates are blank. A filter must return a
`FilterResult` on the same grid with finite estimates at the masked dates.
For moving averages, choose a window wide enough to include observed history
even across publication delays. Filters accept only the target panel.

```python
from functools import partial

from falak_ml.forecast import moving_average_filter

filtered = fit_anomaly_monitor(
    panel,
    as_of=days[70],
    filter_fn=partial(moving_average_filter, window=8),
    method="wasserstein",
    window=3,
)
print(filtered.score(panel).head(3))
```

Use the default Mahalanobis distance for shifts in joint residuals or
`method="kmeans"` with `clusters` for deviations from several typical patterns.
Wasserstein compares the empirical distribution in each recent window with
historical training endpoints, standardized per signal. It averages marginal
distances so a change in dependence alone can go undetected.
With `method="pyod"`, supply a cloneable outlier `estimator` implementing
`fit` and `decision_function` on standardized, flattened windows. It must
assign higher scores to more unusual windows. No outlier package is required
unless you select its estimator.

## Score an existing backtest or sampled forecast

`fit_window_detector` accepts an existing forecast backtest with a chosen
`model` and `horizon` or named, timestamped signals. Reuse the complete
calendar when calling `score` to keep the initial window context.

```python
from falak_ml.forecast import fit_window_detector, sample_nll

signals = panel.rename(columns={"y": "demand"})
shift = fit_window_detector(
    signals, columns=["demand"], method="wasserstein",
    as_of=days[70], window=7, calibration=20,
)
print(shift.score(signals).tail(2))

draws = pd.DataFrame({
    "model": "counts", "unique_id": "south", "ds": days[75],
    "origin": days[75], "horizon": 1, "available_at": days[76],
    "sample": [0, 1, 2, 3], "prediction": [95, 100, 110, 105], "actual": 185,
})
surprise = sample_nll(draws, family="poisson", as_of=days[77])
print(surprise[["prediction", "actual", "anomaly_score"]])
```

Pass complete historical sample rows including each actual and its release
time. The optional `as_of` cutoff restricts scoring to earlier releases.
`sample_nll` estimates parameters separately from the draws of each forecast.
It returns negative log density for continuous outcomes or negative log
probability for counts. A high score means a surprising outcome under the
chosen family. Continuous scores depend on units and may be negative. Use at
least two draws per forecast. Degenerate scales and impossible outcomes raise
an error.

| Family | Parameters estimated from draws | Support |
| --- | --- | --- |
| gaussian | Mean and population standard deviation | Real |
| laplace | Median and mean absolute deviation from it | Real |
| cauchy | Median and half the interquartile range | Real |
| exponential | Mean scale | Nonnegative |
| gamma | Shape and scale by matching mean and population variance | Positive |
| poisson | Mean rate | Nonnegative integer |

## Evaluate alert rankings

Use independent labels for the dates under review. If the spike alone was
an incident, the repeated forecast error a week later counts against precision.

```python
from falak_ml.forecast import anomaly_curves

labels = checks[["unique_id", "ds"]].assign(is_anomaly=checks.ds == days[75])
report = anomaly_curves(checks, labels)
print(report.average_precision, report.roc_auc, report.coverage)
print(report.precision_recall)
```

Both positive and negative examples must have scores. Coverage is the
fraction of annotated checks with a score. The curves pool checked dates
and series, ignoring missing labels and abstentions. For binary alert
evaluation, see [the detection guide](detection.md).

## Compare several scorers on the same forecast errors

Use one replay to compare sensitivity to a sudden spike, a sustained shift
and a single store's errors. The following example continues with the two
series above.

```python
from falak_ml.forecast import AnomalyScorer, fit_anomaly_suite

suite = fit_anomaly_suite(
    panel,
    {
        "spike": AnomalyScorer(),
        "shift": AnomalyScorer(method="wasserstein", window=3),
        "store": AnomalyScorer(component_wise=True, calibration=22),
    },
    as_of=days[70],
    model=seasonal(7),
    windows=50,
    calibration=20,
)
replay = suite.replay(panel, as_of=days[89])
flags = replay.scores.loc[replay.scores.is_anomaly]
stores = flags.loc[flags.scorer == "store"]
assert set(stores.unique_id) == {"south"}
print(stores.merge(replay.residuals, on=["unique_id", "ds"])[
    ["unique_id", "ds", "residual", "p_value"]
])
```

Each origin calls the model or masked filter once for all scorers in that
replay. The suite keeps earlier forecasts needed by trailing windows and
joins the outcomes at scoring time. A late observation can delay one store's
decision while another store remains eligible. Use `replay.residuals` for
released errors and `replay.scores` for decisions, including abstentions.
The `scorer` column identifies the rule and `window` its duration in steps.

Each rule has its own training and calibration periods. A scorer can override
the shared calibration count, as `store` does above. The tail probabilities
apply to individual tests. Evaluate any combined alert rule on fresh data
to measure how often it triggers across all stores and rules.
