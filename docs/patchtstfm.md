# Forecast with IBM Granite PatchTST-FM

Install with `python -m pip install "falak-ml[patchtstfm]"` from a checkout.
[IBM's R1 checkpoint](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r1)
forecasts each target independently. Use a CSV with `unique_id`, `ds` and
`y` on a complete daily grid. Leave additional features out of `known`.

## Compare the mean against a weekly baseline

```python
from falak_ml.forecast import patchtstfm_model, run, seasonal

result = run(
    "daily.csv",
    {"weekly": seasonal(7), "granite": patchtstfm_model()},
    horizon=7,
    windows=4,
    ensemble=False,
    select=False,
)
print(result.leaderboard)
print(result.future)
```

The point forecast integrates the quantile curve and holds the first and
last quantiles constant in the tails. Use `patchtstfm_quantiles` for the
median or any other percentile from 1 to 99. The median is the better choice
for the mean absolute error, which ranks a leaderboard by default.

```python
from falak_ml.forecast import patchtstfm_quantiles, prepare

panel = prepare("daily.csv")
history, future = panel.window(panel.next_date, horizon=7)
predict = patchtstfm_quantiles(quantiles=(0.05, 0.5, 0.95))
print(predict(history, future, freq=panel.freq))
```

Each series has 8,192 slots. The checkpoint reserves at least 128 slots for
the forecast, including any reporting delay. For a 200-step request, it uses
at most the last 7,992 observations. It computes the center and scale from
this retained history. Both factories default to CPU in groups of 16 series.
Set `device="cuda"` for CUDA or lower `batch_size` to reduce memory use.

## Checkpoint and verification

The first forecast fetches `config.json` and approximately 984 MiB of
safetensors from
[revision 151f9c6](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r1/tree/151f9c6d576281b95c2ff784d0863bd3f12c80f1)
under Apache 2.0. Pass a `pathlib.Path` to a directory with both files for
offline use. Reuse a predictor across origins to keep its weights in memory.

Falak adapts the R1 forward pass from
[IBM's code](../THIRD_PARTY_NOTICES.md#ibm-granite-tsfm). It reads the weights
directly and never loads code from a model repository. The offline tests
compare a small network against outputs from IBM's
[Granite TSFM 0.3.12](https://pypi.org/project/granite-tsfm/0.3.12/).
A separate CPU comparison with R1 weights used constant and cosine histories
of 5, 17 and 28 steps at horizons 2, 3 and 10 respectively. Means and the
10th, 50th and 90th percentiles agreed within 0.000001 on those inputs.
