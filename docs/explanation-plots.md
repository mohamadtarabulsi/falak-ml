# Explain one forecast and compare many

Run `python -m pip install "falak-ml[diagnostics]"` for the plots. These
functions return Matplotlib figures and leave display or file output to the
caller.

## Which inputs moved the prediction?

A planner wants to know why a site's second-day prediction differs from
its baseline. Fit one model to two sites and explain a three-day forecast.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(40)
north = pd.DataFrame({
    "unique_id": "north",
    "ds": pd.date_range("2026-01-01", periods=len(days)),
    "y": days + np.sin(days),
})
south = north.assign(unique_id="south", y=300 - north.y)
data = pd.concat([north, south], ignore_index=True)
design = forecast.preprocess_regression(data)
values = forecast.shap_values(design.fit(), design, horizon=3)
local = forecast.plot_contributions(
    values, unique_id="north", horizon=2, model="Ridge", top=3
)
print(local.axes[0].get_xlabel())
```

Teal bars raise the prediction and orange bars lower it. Add their signed
values to the baseline to recover the forecast. With `top=3`, the smaller
effects share one bar and may cancel out. A separately displayed additivity
error, when available, closes the gap between the sum and the model output.
This error measures how well the explanation reconstructs the prediction.
Measuring accuracy requires actual outcomes.

Compare inputs across both sites and all three leads with a single chart.

```python
summary = forecast.plot_contributions(values, aggregate=True, model="Ridge")
print(summary.axes[0].get_xlabel())
```

Each of the six forecasts gets equal weight. A bar now shows the mean
absolute effect in target units. Larger-scale series can dominate.
Use `unique_id`, `horizon` or `origin` to narrow the comparison. When
the input names several models, select one with `model`. Each selected
forecast must have a complete, consistent set of features.

Pass the full result of [regression explanations](shap_values.md),
[neural explanations](neural-shap.md) or [grouped Shapley
values](shapley.md). For a recursive model, check which inputs at
later leads depend on previous predictions.

## Where did the network place attention?

Follow the [neural setup](neural.md) first. Train a small temporal fusion
model and inspect its second prediction block. A single training epoch
keeps this example quick.

```python
network = forecast.neural(
    "tft", context=8, block_size=3, hidden_size=8, epochs=1
).fit(data)
report = network.report(data, horizon=6)
attention = forecast.plot_attention(
    report, unique_id="north", block_start="2026-02-13", top=3
)
print(attention.axes[0].get_title(loc="left"))
```

The origin is February 10. February 13 starts a new block whose context
already includes three forecasts. Each row shows how one query distributes
its weight across keys. A dashed line separates history from the prediction
block when both occur. Selection bars average the weights of each input
over the positions in that stage. Grouping small weights keeps the displayed
total at 100 percent.

For PatchTST choose a `channel` such as `"y"`. Each patch label includes
both endpoints. If a report separates quantile conditions, supply
`condition` as well. Attention and selection describe internal weights.
Use contribution plots for signed effects in forecast units. Neither
establishes a causal relationship.
