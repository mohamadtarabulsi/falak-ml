# Deploy only the selected forecasts

Use `compact_predictor` after comparing candidates to keep the blend and
every model that contributes to it. The function creates a second predictor
without running a new search or changing any forecasts. Pass `keep` to
include a fallback or a baseline for monitoring.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.predictor_compact import compact_predictor

history = pd.DataFrame({
    "ds": pd.date_range("2020-01-01", periods=60),
    "y": [2, 0, 1] * 20,
})
candidates = {
    "recent": forecast.model("naive"),
    "previous": forecast.model("seasonal", period=2),
    "weekly": forecast.model("seasonal", period=7),
}
full = forecast.Predictor(1).fit(history, models=candidates, windows=3)
selected = compact_predictor(full)
print(full.weights, selected.model_names)

with TemporaryDirectory() as directory:
    path = Path(directory) / "selected.falak"
    selected.save(path)
    deployed = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(deployed.predict(), full.predict())

with_fallback = compact_predictor(full, keep="weekly")
baseline = with_fallback.predict(model="weekly")
```

The compact predictor retains the original votes. Its leaderboard, fit
summary, validation and calibration rows include only the retained models
and their ensemble. Any search budget report still describes the original
search. Calling `update` or `refit_full` on the compact copy affects only
that copy and its retained candidates. Keep the original to revisit other
models later.

Every retained model must support [predictor archives](predictor.md) to
save the result. An unsupported candidate with zero weight can be left out.
Compaction preserves the full active history and any source calibration
targets after transfer. Treat the archive as sensitive training data.
