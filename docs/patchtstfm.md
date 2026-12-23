# Forecast with IBM Granite PatchTST-FM

Install with `python -m pip install "falak-ml[patchtstfm]"` from a checkout.
[IBM's R1 checkpoint](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r1)
forecasts each target independently. Use a CSV with `unique_id`, `ds` and
`y` on a complete daily grid. Leave additional features out of `known`.

## Compare the median against a weekly baseline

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

The point forecast is the median, which is the better choice for the mean
absolute error that ranks a leaderboard by default. Pass `point="mean"` for
the lowest squared error. The mean integrates the quantile curve and holds
the first and last quantiles constant in the tails. Use
`patchtstfm_quantiles` for any percentile from 1 to 99.

```python
from falak_ml.forecast import patchtstfm_quantiles, prepare

panel = prepare("daily.csv")
history, future = panel.window(panel.next_date, horizon=7)
predict = patchtstfm_quantiles(quantiles=(0.05, 0.5, 0.95))
print(predict(history, future, freq=panel.freq))
```

Falak reads a history of more than 512 rows three times: all of it, its last
512 rows and its last 256 rows. The forecast is the average of the three. The
network scales a history by all its rows, so the latest rows alone tell it
more about the level and the pattern of today. For horizons above 128 steps
the two shorter histories grow to four and two horizons. Pass `average=False`
to read each history once, as IBM's package does. That takes about half as
long for histories of 1,000 rows.

## After a sudden jump

A price list changes, a shop doubles its size or a counter is replaced, and
the series goes on at another level. The old rows would pull the forecast back
to the old level for months. Falak therefore moves the rows before such a jump
to the new level, by a factor if the usual movements grew with the level and
otherwise by the difference. A jump needs a gap between the latest 8 to 256
rows and the range of the 256 rows before that is wider than both ranges. For
data within the day the new level must have lasted one day, since a shorter
change may be an outage. `average=False` leaves this out too.

On 139 daily M4 series that chose nothing, the error 8 to 250 days after a
jump fell from 5.8 to 2.8 times the usual daily change. On monthly data it
fell from 7.1 to 6.0. A series that falls back to its old level after the
forecast starts gets a worse forecast than before.

## Accuracy

The average was chosen on every other series of M4, NN5, electricity and
pedestrian data and then measured on the remaining ones. The table has the
mean absolute scaled error there (lower is better):

| Data | Series | Mean of one reading | Falak's default |
| --- | --- | --- | --- |
| M4 hourly, 48 steps | 207 | 0.780 | 0.724 |
| M4 daily, 14 steps | 50 | 1.203 | 1.144 |
| M4 weekly, 13 steps | 100 | 0.388 | 0.361 |
| M4 monthly, 18 steps | 200 | 1.053 | 1.033 |
| NN5 daily, 14 steps | 55 | 0.577 | 0.559 |
| Electricity hourly, 48 steps | 60 | 1.182 | 1.100 |
| Pedestrians hourly, 48 steps | 32 | 0.437 | 0.403 |

On six periods of half-hourly electricity demand in Australia the average was
neither better nor worse, since 256 rows are less than a week there.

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
