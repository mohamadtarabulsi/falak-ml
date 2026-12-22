# Start with an offline forecast

```python
from falak_ml import forecast

models = {
    "balanced": forecast.pretrained(),
    "weekly": forecast.pretrained("weekly"),
    "repeat": forecast.seasonal(7),
}
run = forecast.run("examples/daily.csv", models, horizon=7, windows=5)
print(run.leaderboard)
print(run.future)
```

Both small linear models ship in the wheel. They need 28 released
observations per series and no network access. Each predicts seven
values at once from a normalized window, then advances in blocks for
longer horizons. They use only past targets. The weekly variant emphasizes
seven-period cycles. The balanced variant covers several periods.

[The training script](../tools/pretrain.py) generates 65,536 windows
per variant from synthetic trends, cycles, noise and shocks. It fits a
regularized linear map with a fixed seed. Run `python tools/pretrain.py`
from the repository root to rebuild the two JSON files. Floating-point
rounding can vary by numerical library.

Use them on daily or slower data only. A window of 28 hours covers little more
than one day. On the hourly series of the public
[M4 data](https://github.com/Mcompetitions/M4-methods), 48 steps ahead, the mean
scaled error (MASE) was 9.6 for `balanced` and 11.9 for `weekly`, against 1.2
for repeating the last 24 hours. Both models therefore warn when the calendar
is faster than daily, and no automatic preset includes them.

These projections give a quick point of comparison when compute or data
is limited. Check the leaderboard on a reserved period from your own
series before choosing one.

## Save and update a comparison

The predictor can compare the two offline models with a seasonal baseline,
then save the model selection and the history needed for the next forecast.
It records a digest of each projection so loading the saved predictor fails
if a later installation has different coefficients.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from falak_ml import forecast

predictor = forecast.Predictor(7).fit(
    "examples/daily.csv",
    {
        "weekly": forecast.pretrained("weekly"),
        "balanced": forecast.pretrained(),
        "repeat": forecast.seasonal(7),
    },
    windows=3,
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "daily.falak"
    predictor.save(path)
    saved = forecast.Predictor.load(path)
    print(saved.predict())
```

Call `saved.update(new_rows)` as actuals arrive. The projections use the
latest 28 released values of each series and keep their original weights.
