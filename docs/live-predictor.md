# Adapt a forecast ensemble after deployment

Use `LivePredictor` to learn from forecasts your application actually issued.
It starts with a fitted [Predictor](predictor.md) and keeps its original votes
until complete outcomes arrive. The example changes from alternating demand to
steady demand. After the first complete two-day forecast, repeating yesterday
beats repeating the last two days.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.live_predictor import LivePredictor

data = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=60),
    "y": [0, 1] * 20 + [1] * 20,
})
base = forecast.Predictor(2, metric="mae").fit(
    data[:40],
    {"one": forecast.seasonal(1), "two": forecast.seasonal(2)},
    windows=3,
)
live = LivePredictor(base, ensemble_size=1)
assert live.weights == {"one": 0.0, "two": 1.0}
first = live.predict()
live.update(data[40:41])
assert live.weights == base.weights
second = live.predict()
live.update(data[41:42])
assert live.weights == {"one": 1.0, "two": 0.0}
print(live.leaderboard()[["model", "mae"]])
print(live.updates)

with TemporaryDirectory() as folder:
    path = Path(folder) / "demand.falak"
    live.save(path)
    resumed = LivePredictor.load(path)
    pd.testing.assert_frame_equal(resumed.forecasts, live.forecasts)
```

The deployed ensemble has a mean absolute error of 0.5 on that first
two-day forecast, even after its votes change. `live.forecasts` retains the
original predictions of every member and the weighted blend. Pending outcomes
remain missing. The leaderboard includes all fully resolved origins, even
ones outside the window used to adjust votes. Overlapping forecasts count
separately because they answer questions at different issue dates.

## Issue and update

- Call `predict(future)` at most once per origin. Include future inputs and
  release timestamps as for the base predictor. Keep the returned forecasts
  to serve repeated requests. An update without a preceding forecast skips
  that origin without manufacturing training evidence.
- Append contiguous observations for the whole panel with `update(data)`.
  Every target must be released strictly before the resulting next origin.
  Supply explicit `available_at` for delayed releases. If needed, wait until
  a complete released batch can be appended. Each origin enters vote
  selection only when every series and lead has an observed outcome.
- Configure `min_windows` to require more evidence than the default one
  window. Use `max_windows` to restrict selection to recent complete windows.
  The original objective and horizon weights drive greedy selection with
  up to `ensemble_size` votes. With one vote the lowest-loss member wins.
  `live.updates` reports the member weights, the number of windows used,
  whether a refit ran after each successful update and the reason.
- A model that the original fit [prefers](predictor-quality.md#start-with-a-pretrained-model),
  such as `chronos` in a pretrained preset, stays until at least three live
  windows show with 90% confidence that a blend is better.
- By default, updates refresh member histories and retain fitted parameters.
  Use `refit_every=k` for a full retraining every k successful update calls.
  The base predictor remains unchanged. The live estimator requires point
  forecasts. It rejects predictors with calibration evidence because changing
  the blend changes the residual distribution.

## Replace validation windows as live observations arrive

Set `seed_validation=True` to keep the most recent validation forecasts
in the first live votes. Each newly resolved forecast replaces the oldest
window. The cap defaults to the original number of validation origins.
With an explicit `max_windows`, selection keeps up to that many recent
origins across both sources. The `min_windows` threshold always counts
completed live forecasts alone.

Continue the example above. The two older windows initially keep the
two-day seasonal model ahead. After three live forecasts have resolved,
only the new demand pattern affects selection.

```python
rolling = LivePredictor(base, seed_validation=True, ensemble_size=1)
rolling.predict()
rolling.update(data[40:42])
evidence = rolling.selection_predictions()
assert set(evidence.origin) == set(data.ds.iloc[[36, 38, 40]])
assert rolling.weights == {"one": 0.0, "two": 1.0}
assert rolling.forecasts.origin.nunique() == 1

for start in (42, 44):
    rolling.predict()
    rolling.update(data[start : start + 2])
assert rolling.weights == {"one": 1.0, "two": 0.0}
assert set(rolling.selection_predictions().origin) == set(data.ds[40:46:2])
assert not rolling.updates.refit.any()
```

`selection_predictions()` returns the member forecasts used for the latest
vote. The table is empty until enough live windows have resolved. The
leaderboard and forecast journal still cover only forecasts issued by this
service. The window count in `updates` includes any validation dates used.

Seeding requires ordinary rolling validation on the current panel.
Falak checks every member's training cutoff, target releases, forecast
keys and the saved ensemble prediction. It rejects calibration blocks,
staged ensembles, transferred validation from other IDs and predictors
fitted without validation. Leave seeding disabled to use only live errors.

## Add ranges

`live.ranges(level=0.9)` adds a lower and an upper limit to every issued
forecast. They adapt to the outcomes, and `live.range_report()` explains how.
See [Keep the ranges of a live forecast honest](ranges-that-adapt.md).

## Related guides

- [Try a new model beside the live one](model-trial.md) before you switch.
- [Keep forecasting when an input is missing](missing-inputs.md).
- [Change a forecast by hand and see if it helped](adjustments.md).

## Save and resume

The archive contains the current predictor and a JSON journal with pending
forecasts and decisions. The usual predictor model and checkpoint restrictions
apply. Pass `checkpoints=` to `LivePredictor.load` when required. Loading
replays vote selection and checks the recorded blends. Only load archives
from trusted storage. The journal cannot authenticate who issued forecasts.
Keep an eye on long-running deployments. The journal retains all forecasts
even with `max_windows` set and has a 64 MiB limit. The entire archive
must fit within 1 GiB.
