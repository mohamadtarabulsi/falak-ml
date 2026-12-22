# Forecast a weekly pattern that changes during promotions

Run `python -m pip install "falak-ml[prophet]"`. A store runs promotions
according to a published schedule. Use a binary gate to estimate a weekly
effect only on those days, alongside the regular weekly cycle. A separate
price regressor can scale the trend.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

t = np.arange(140)
promo = (t % 20 < 8).astype(int)
price_change = 0.1 * np.cos(t / 9)
data = pd.DataFrame({
    "unique_id": "shop",
    "ds": pd.date_range("2025-01-01", periods=len(t)),
    "y": (80 + 0.1 * t) * (1 - price_change)
         + (2 + 9 * promo) * np.sin(2 * np.pi * t / 7) + np.cos(t),
    "promo": promo,
    "price_change": price_change,
    "known_at": pd.Timestamp("2024-12-15"),
})
terms = dict(
    weekly_seasonality=True,
    seasonalities=[dict(
        name="promo_week", period=7, fourier_order=3, condition_name="promo"
    )],
    regressors={"price_change": dict(
        prior_scale=0.2, mode="multiplicative", standardize=False
    )},
    seed=22,
)
scores = forecast.backtest(
    data, {"shop": forecast.prophet(**terms)},
    known=("promo", "price_change"), horizon=7, windows=3,
)
print((scores.prediction - scores.actual).abs().mean())
paths = forecast.prophet_samples(num_samples=100, **terms)
```

Pass integers 0 and 1 in each condition column for both training and
forecast dates. The gate switches a Fourier term on or off. It has no
separate coefficient. Add a second column if promotions also shift the
overall level. Each other known regressor uses Prophet's defaults unless
you supply settings for that column. Both point estimates and sampled
paths accept the same terms.

The example assumes the entire price and promotion schedule was published
in December. Use the actual publication time for each row. Every forecast
origin requires all inputs, including dates in any reporting gap, to have
been published strictly earlier. For the live horizon, supply the schedule
on future rows with missing targets to `forecast.run`.

## Explain a forecast

Use `components` to see how the fitted trend, promotion pattern and price
changes combine on each forecast date. This week spans the end of a promotion.
The panel checks the publication dates before returning the inputs.

```python
panel = forecast.prepare(data, known=("promo", "price_change"))
history, future = panel.window(panel.next_date - pd.Timedelta(16, "D"), 7)
report = paths.components(history, future, freq="D")
print(report[["ds", "trend", "promo_week", "price_change", "yhat"]])

np.testing.assert_allclose(
    report.yhat,
    report.trend * (1 + report.multiplicative_terms) + report.additive_terms,
)
```

`promo_week` is an additive contribution in target units. It is zero on
days without a promotion. `price_change` is a fraction of the trend, so
multiply it by `trend` to get its contribution in target units. The two
total columns already include these terms. Both `prophet` and
`prophet_samples` fit the supplied history and return the same deterministic
components in future row order. This call skips interval simulation.

## Save a known event calendar

Pass a holiday table when a scheduled event can affect demand on nearby
days. Include future events so the saved predictor can forecast their
effects without a separate calendar file.

```python
from tempfile import TemporaryDirectory
from pathlib import Path

events = pd.DataFrame({
    "holiday": "store_festival",
    "ds": pd.date_range("2025-01-05", periods=6, freq="28D"),
    "lower_window": -1,
    "upper_window": 1,
    "prior_scale": 2.0,
})
model = forecast.prophet(holidays=events, changepoints=data.ds.iloc[[35, 70]])
sales = data[["unique_id", "ds", "y"]]
predictor = forecast.Predictor(7).fit(sales, {"events": model}, windows="auto")
with TemporaryDirectory() as folder:
    path = Path(folder) / "sales.fv"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(predictor.predict(), restored.predict())
```

The archive stores the event names and dates, optional paired day offsets,
and optional positive prior scale per event name. The index is ignored.
Only include dates announced before the earliest validation origin.
For a schedule revised during validation, use a known regressor with
publication timestamps instead. Automatic windows require each explicit
changepoint to lie within every training history. With a date pair in
`changepoint_range`, each history must contain an observation in that span.
