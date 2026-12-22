# Forecast transformer oil temperature

Compare a persistence baseline and a regression on the hourly ETTh1 data.
This example forecasts a day at a time on four dates, spaced 30 days apart.
Each fit uses the preceding 30 days. The six load readings are measured
alongside the oil temperature. Each forecast sees only readings from its
history.

Install the [forecast extra](../README.md), then run the example. The first
call downloads the pinned CSV and validates its size and SHA-256 digest.
Pass `offline=True` on later calls to require the cached file.

```python
from falak_ml.forecast import ett_benchmark, regression, seasonal

benchmark = ett_benchmark("etth1", task="MS", cache_dir=".falak-data")
print(benchmark.train.head())
print(benchmark.past)

models = {
    "last": seasonal(1),
    "ridge": regression(lags=(1, 24), windows=(), strategy="stacked"),
}
validation = benchmark.backtest(models, horizon=24, step=720, max_history=720)
assert validation.ds.min() == benchmark.validation.ds.min()
assert validation.train_end.min() == benchmark.train.ds.max()
errors = (validation.prediction - validation.actual).abs()
print(errors.groupby(validation.model).mean().round(3))
```

On these 96 validation observations, mean absolute error in the original
temperature units was 1.800 for persistence and 1.610 for regression.
Select a model using validation, freeze the choices and then run it on
the test dates.

```python
test = benchmark.backtest(
    {"ridge": models["ridge"]},
    horizon=24,
    step=720,
    max_history=720,
    split="test",
)
assert test.ds.min() == benchmark.test.ds.min()
assert test.train_end.min() == benchmark.validation.ds.max()
print((test.prediction - test.actual).abs().mean())
```

## Choose a target and frequency

| Task | Targets | Historical load inputs |
| --- | --- | --- |
| `S` | Oil temperature (`OT`) | None |
| `MS` (default) | Oil temperature | `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL` |
| `M` | All seven series | Each channel is a target with its own ID |

`M` returns a long panel. Whether series share information depends on the
model. `MS` passes the six loads through the `past` argument of
`forecast.backtest`. A target-only baseline ignores them. Like the targets,
the readings are assumed available just before the next timestamp. For
other publication times, add the appropriate release columns to the split
frames and follow the [forecasting guide](../README.md).

| Data | Sample interval | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| `etth1`, `etth2` | 1 hour | 8,640 | 2,880 | 2,880 |
| `ettm1`, `ettm2` | 15 minutes | 34,560 | 11,520 | 11,520 |

These are consecutive, disjoint sample counts per series, beginning
July 1, 2016. The dates follow the [hourly](https://github.com/zhouhaoyi/Informer2020/blob/29f2a739226a509202a092b464163da81fa74960/data/data_loader.py#L50-L51)
and [quarter-hourly](https://github.com/zhouhaoyi/Informer2020/blob/29f2a739226a509202a092b464163da81fa74960/data/data_loader.py#L136-L137)
Informer benchmark boundaries, using 12, 4 and 4 periods of 30 days.
`load_dataset("etth1")` returns the entire raw panel, including the tail
after the last benchmark date.

The helper refits at each forecast origin using only the history available
by that point. It keeps raw units, defaults to non-overlapping horizons and
drops any partial final window. Set `step=1` for overlapping forecasts at
every timestamp. For protocols that reuse frozen weights or standardize
errors, use the three frames directly and fit preprocessing only on the
training rows. Report the fit policy, horizon, stride and scale alongside
any benchmark score.

Data from Haoyi Zhou and colleagues, [ETDataset](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07).
The original files are licensed under [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/).
Keep the cache out of version control and avoid redistributing adapted data.
