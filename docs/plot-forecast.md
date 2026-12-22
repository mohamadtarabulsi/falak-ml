# Plot a forecast against what happened

`forecast.plot_forecast` draws one panel per series. A dashed line marks the
forecast origin in UTC. Compare the forecast and its uncertainty band with
the crosses marking held-out observations. The function returns a Matplotlib
figure you can save on a server or display in a notebook.

Install the plotting dependencies and run the [saved predictor
example](../examples/plot_forecast.py) from the repository root.

```sh
python -m pip install "falak-ml[diagnostics]"
python examples/plot_forecast.py --output forecast.png
```

The example sets the final week aside, fits and reloads a predictor, then
plots its 80% intervals alongside the actual values for both locations.

## Inspect one rolling forecast

```python
import pandas as pd

from falak_ml import forecast

data = pd.read_csv("examples/daily.csv")
rows = forecast.backtest(
    data,
    models={"week": forecast.seasonal(7), "last": forecast.seasonal(1)},
    windows=8,
    horizon=7,
    step=1,
    level=0.8,
)
figure = forecast.plot_forecast(
    data, rows, model="week", ids=["east", "west"], max_history=28
)
figure.savefig("week.png", dpi=145)
```

The default is the latest origin for each series, so series that end on
different dates can have different cutoffs. Pass `origin="2025-03-30"` to
inspect a particular forecast. Choose a single `model` for a table with
multiple models. `ids` sets the panel order. Omit it to show all series.

The dark line covers the last 60 released observations by default. Use
`max_history=None` for all available history. Pass a prepared panel, a
table or a [supported file](../src/falak_ml/forecast/data.py) with
`ds`, `y` and the same `unique_id` as the forecasts. For delayed labels
include `available_at`. Both the observation date and its release must
precede the origin. The chart also respects `train_end` when supplied.
The history provides context and may extend before the training window.

Backtests supply the held-out `actual` column. For a saved predictor, pass
`actuals=` with a separate table of observations in the same format as the
history. The chart matches series and date, leaving gaps for outcomes
that have yet to arrive. Conflicting values at the same key raise an error.
Use `show_actuals=False` to hide the outcomes entirely.

## Read the uncertainty band

| Forecast table | Chart |
| --- | --- |
| `predict()` or point backtest | Line through `prediction` |
| `predict_intervals()` or calibrated backtest | Point forecast and shading from `lower` to `upper` where both exist |
| `predict_quantiles()` or long quantile table | Band between the outermost quantiles and a median line if supplied. Otherwise the lines show the outer quantiles. |
| Long table with `sample` | Empirical median and 10th to 90th percentiles across paths at each date |

The chart does no fitting or calibration. Early backtest origins can have
too few released errors for intervals. Points remain visible when bounds
are missing, and isolated intervals appear as vertical bars.
