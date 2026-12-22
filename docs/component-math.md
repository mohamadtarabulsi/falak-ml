# Combine series without losing publication dates

Subtract daily costs from gross sales to model net sales. Costs arrive three
days late, so the January 1 result first becomes usable at the January 5
daily origin. A release exactly at the origin is still unavailable.

```python
import pandas as pd

from falak_ml.forecast import Components, component_math

dates = pd.date_range("2024-01-01", periods=5)
gross = Components([12, 20, 32, 40, 50], dates=dates, available_at=dates)
costs = Components(
    [2, 5, 3, 8, 6],
    dates=dates,
    available_at=dates + pd.Timedelta(3, "D"),
)
net = gross - costs
assert net.available_at.iloc[0, 0] == dates[3]
history, future = net.to_panel().window(dates[4], 1)
assert history["y"].tolist() == [10.0]
assert future["ds"].tolist() == dates[1:].tolist()
```

The extra future rows bridge the unpublished days. The model has to
forecast through them before it reaches January 5. For each timestamp and
component, the result takes the later release of the two operands.

## Alignment and units

Use `+`, `-`, `*` and `/` with another `Components` object or a finite
scalar. The operands must share the same timestamps and component names.
The right operand is reordered by name, keeping the left operand's order.
Static attributes must agree. Align dates and convert units before arithmetic.
Division by zero and numerical overflow raise a `ValueError`.
`-net`, `abs(net)`, `net**2` and `round(net, 1)` change every value.
`net == other` is true only if all values, dates, names, release times and
fixed attributes match.

If neither source tracks releases, the result also leaves them unspecified.
When only one source tracks releases, the other one's values count as
released in the last nanosecond of their period. Supply real release times
if they arrive later. The frequency is read from the dates.

```python
fees = Components([1, 2, 1, 3, 2], dates=dates)
after_fees = net - fees
assert after_fees.to_wide().iloc[0, 0] == 9
assert (after_fees * 100).to_wide().iloc[0, 0] == 900
```

With fewer than three dates, name the frequency yourself with
`component_math(net, "-", fees, freq="D")`. The change since last week is
`sales - sales.shift(7)` after `align`, or directly `sales.diff(periods=7)`.

## Keep scenario paths paired

Two sampled operands pair draws by position. Supply paths representing
the same scenarios in the same order. To apply a deterministic amount
to every path, opt in to broadcasting. This never forms a cross product.

```python
paths = Components([[[10, 12]], [[14, 17]]], dates=dates[:2])
fee = Components([2, 3], dates=dates[:2])
adjusted = component_math(paths, "-", fee, broadcast=True)
assert adjusted.to_array().tolist() == [[[8, 10]], [[11, 14]]]
```
