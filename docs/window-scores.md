# Trace an unusual forecast back to its dates

A score at Thursday's close might cover Tuesday through Thursday. To
investigate Tuesday, average the windows ending Tuesday, Wednesday and
Thursday. This retrospective view helps locate an event that triggered
several neighboring alerts. Keep the original trailing decisions for
notifications, since later windows can change a point's score.

Run `python -m pip install "falak-ml[diagnostics]"` for plotting. The
projection alone uses the forecast extra.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2026-01-01", periods=40)
data = pd.DataFrame({
    "unique_id": "north",
    "ds": dates,
    "y": np.arange(40, dtype=float),
    "available_at": dates + pd.Timedelta(2, "h"),
})
data.loc[33, "y"] += 22
monitor = forecast.fit_anomaly_monitor(
    data, as_of=dates[30], model=forecast.seasonal(1),
    window=3, windows=24, calibration=6, alpha=0.15,
)
cutoff = dates[39]
scores = monitor.score(data, as_of=cutoff)
points = forecast.project_window_scores(
    scores, window=monitor.window, as_of=cutoff
)
print(points[["ds", "point_score", "n_windows", "available_at"]])
assert points.n_windows.tolist() == [3] * 7 + [2, 1]
assert points.available_at.iloc[0] == data.available_at.iloc[32]

labels = data.loc[[32, 33, 34], ["unique_id", "ds"]].copy()
labels["is_anomaly"] = [False, True, False]
labels["available_at"] = [dates[35], dates[36], cutoff]
figure = forecast.plot_anomaly_monitor(
    monitor, data, as_of=cutoff, labels=labels
)
assert len(figure.axes) == 3
# In a script, use figure.savefig("investigation.png", dpi=150).
```

The top panel displays each forecast and the outcome known by the cutoff.
Diamonds mark flagged window endpoints in the middle panel. The dashed line
is the projected mean. Only two annotations are visible in the last panel.
The third arrived exactly at the exclusive cutoff. With several series, pass
`unique_id="north"` to select one. A joint detector still scores the whole
panel. Fit with `component_wise=True` for individual decisions.

## Interpret incomplete evidence

- Keep one row per scheduled observation, including abstentions. The window
  counts rows within each stream, so dropping a missing date changes which
  observations a score covers. Streams use `unique_id` and any supplied
  `model`, `horizon` and `signal` columns.
- `point_score` averages available scores. Its `available_at` is the latest
  release among the contributors, which can arrive out of order. Set
  `min_windows=monitor.window` to suppress estimates with partial support.
  A suppressed point retains `n_windows` and has no release timestamp.
- Use UTC timestamps without timezone information. For a historical view,
  always pass the cutoff. A later projection can include information that
  was unavailable on the affected date. For example, the first point in this
  replay incorporates two later endpoints.
