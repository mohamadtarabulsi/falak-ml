# Prediction intervals for new series

A predictor trained on one group of stores can forecast a new group with
different sales volumes. Before trusting its intervals, choose which
historical errors should set the width. The default replays the new stores
at earlier dates. It keeps the fitted models and ensemble weights fixed.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def sales(region, start, units):
    day = np.arange(100)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": f"{region}-{i}",
                    "ds": pd.date_range(start, periods=len(day)),
                    "y": units * (12 + i + np.sin(day / 3) + day / 20),
                }
            )
            for i in range(3)
        ],
        ignore_index=True,
    )


train = sales("north", "2024-01-01", 20)
new = sales("west", "2025-01-01", 50)
predictor = forecast.Predictor(2, metric="mae").fit(
    train,
    models={"last": forecast.model("naive"), "ridge": forecast.regression()},
    windows=3,
    calibration_windows=12,
)
local = predictor.transfer_intervals(new, windows=10, level=0.8)
print(local[["unique_id", "ds", "prediction", "lower", "upper"]])

for method in (
    "error_scaled",
    "scale_aligned",
    "weighted_conformal",
    "scale_aligned_weighted",
):
    # Example target mix with twice as many high-volume stores.
    ratios = {
        f"{region}-{i}": ratio
        for region in ("north", "west")
        for i, ratio in enumerate((1.0, 1.0, 2.0))
    }
    result = predictor.transfer_intervals(
        new,
        method=method,
        weights=ratios if "weighted" in method else None,
        level=0.8,
    )
    print(method, result[["effective_n", "query_mass"]].iloc[0])
```

Supply known future covariates through `future=`, as for `predict`.
Use fresh IDs and the same feature schema. The original predictor and
its forecasts stay unchanged. Select a single fitted model with `model=`.

| Method | Evidence and use case |
| --- | --- |
| `recalibrate` | Replay target history when enough outcomes have been released. Source calibration windows are optional. |
| `error_scaled` | Adjust source errors by the ratio of target to source error spread from a shorter target replay. Start with the interquartile range of absolute errors. Ties fall back to standard deviation and then mean absolute error. |
| `scale_aligned` | Divide each source error by its series' scale and restore target units after calibration. Scale comes from first differences using median absolute deviation or `scale="std"`. |
| `weighted_conformal` | Emphasize source series with attributes more typical of the target group. |
| `scale_aligned_weighted` | Apply both scale adjustment and importance weighting. |

Suppose every source error is 1 and every target error is 7. Both
distributions have zero spread. `error_scaled` uses the ratio of mean
absolute errors, so the multiplier is 7 and the interval widens accordingly.
If only one sample is entirely zero, use `recalibrate`. A multiplicative
adjustment cannot recover the scale in that case.

For the last four options, reserve source calibration windows during fitting.
Source scales and domain features use observations released before the
first calibration window. Target replay uses `windows` and `step`. Its
outcomes must be available at the forecast origin. A constant series has
no usable difference scale. Use replay instead.

## Read the diagnostics

- `n_calibration` counts errors in the group. The default groups by lead.
  Use `by=()` to pool leads or `by=("unique_id", "horizon")` to keep
  replay errors separate for each series and lead.
- `effective_n` measures the concentration of error weights. It does
  not account for temporal dependence.
- `query_mass` is the new observation's share of the total weight.
  Each forecast reserves this mass for an unseen error, so a large
  weight can make the requested bound infinite. In this case Falak raises
  an error. Increase the calibration sample, pool groups or reduce `level`.

Weighted methods use [out-of-fold density ratios](density-ratio.md)
from series means, standard deviations, counts and absolute changes.
To use your own ratios pass `weights=` with one weight per source
and target ID, on a common scale. [Weighted conformal inference](https://arxiv.org/abs/1904.06019)
assumes a stable conditional response law under covariate shift.
Estimated ratios, serial dependence and changing dynamics can break
coverage. Test on a later time block for each group.

The default `score="absolute"` returns symmetric bounds.
`score="signed"` estimates both tails from signed residuals.
`score="distribution"` assigns half of each error's weight to each sign.
For either two-tail method, `lower_tail=0.25` allocates one quarter of
the allowed misses below the interval. Smaller tail probabilities require
more calibration evidence.
