# Forecast counts and simulate demand

Use `poisson_model` for the expected number of arrivals, orders or incidents.
An average of 2.3 orders is a valid point forecast. Use `poisson_quantiles`
when you need integer thresholds for individual dates. Use
`poisson_samples` to estimate an event spanning several dates, such as
running out of stock before the next delivery.

To compare these forecasts on the same dates, pass `forecast.model("poisson")`,
`forecast.model("hurdle")` and `forecast.model("negative_binomial")`
to `Predictor.fit`. You can also use `fit_single` when you already know
which model to use. Saved predictors retain the lag choices and built-in
estimators. For custom occurrence or size estimators, use `forecast.run`
directly.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=112)
rng = np.random.default_rng(7)
history = pd.DataFrame({
    "unique_id": "shop",
    "ds": dates,
    "y": rng.poisson(np.where(dates.day_of_week >= 5, 7, 3)),
})

result = forecast.run(
    history, {"orders": forecast.poisson_model()}, horizon=7, windows=4
)
print(result.future)

levels = forecast.probabilistic(
    history, {"orders": forecast.poisson_quantiles()}, horizon=7
)
print(levels.head(3))

paths = forecast.probabilistic(
    history, {"orders": forecast.poisson_samples(samples=1000, seed=12)},
    horizon=7,
)
weekly = paths.groupby("sample")["prediction"].sum()
print("Chance of exceeding 30 units", (weekly > 30).mean())
```

## Give some days less weight

Suppose the till was down on some days and recorded only a few sales. Keep
those rows, since the calendar must stay complete, and give them weight 0.

```python
down = rng.random(len(dates)) < 0.2
sales = history.assign(
    y=np.where(down, 0, history["y"]), cost=np.where(down, 0.0, 1.0)
)
counts = {
    name: forecast.model(name)
    for name in ("poisson", "hurdle", "negative_binomial")
}
for column in (None, "cost"):
    predictor = forecast.Predictor(7, sample_weight=column)
    predictor.fit(sales, counts, windows=2)
    week = predictor.predict(model="poisson")["prediction"].sum()
    print(column, round(week, 1))
```

```text
None 22.6
cost 32.0
```

The rule that made these data gives 29 units a week on average. Without
weights the forecast repeats the faulty records and comes out too low.

`fit_quantiles` takes the same column and returns the range around it:

```python
ranges = predictor.fit_quantiles(sales, preset="counts", windows=2)
print(ranges.predict_quantiles(model="hurdle").head(3))
```

The weights reach every part of the three models: the mean, the chance of a
sale, the size of a sale and the estimated variance. A row of weight 2 counts
like two equal rows. Rows of weight 0 are left out of training, but their
values still enter the lags of later days. For the default Poisson and
negative binomial models only the ratios between weights matter. The hurdle
model finds the chance of a sale with a logistic regression whose penalty is
fixed, so multiplying every weight by 1000 also weakens that penalty. Your own
estimators must accept `sample_weight`. See
[training weights](forecast-inputs.md) for the rules on the column.

The models pool the examples of all series. A shop that opened later joins
with the days it has, in `Predictor` and in `fit_quantiles`. All series must
end on the same date.

A weather forecast that covers two days can't inform the third. Give
`Predictor` the option `known_by_horizon={3: []}`, and the direct and stacked
count models leave the input out of day 3. `fit_quantiles` does the same. See
[different features at different horizons](horizon-features.md).

## Choose the forecast

- `poisson_model()` and `poisson_quantiles()` fit a separate mean for each
  lead. Use `strategy="stacked"` to share one model with a lead feature.
  Quantiles invert the Poisson CDF at each fitted mean.
- `poisson_model(strategy="recursive")` feeds the previous mean back into
  the features. This is a plug-in forecast. With nonlinear features or
  rates it can differ from the average of many simulated trajectories.
- `poisson_samples()` fits one step and feeds each sampled count back into
  that path's own lags and rolling summaries. Each draw uses a fresh
  independent Poisson innovation, including through any publication delay.
  Sum within a sample before estimating a quantile of total demand.

The default regressor is scikit-learn's
[PoissonRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html)
on standardized features. A custom `estimator=` must be a cloneable
regressor returning nonnegative conditional means. Set its random seed
separately. If all eligible training labels in a fit are zero, the rate
is zero. Counts must be integers from zero through `2**52`. Fitted means
must stay within the same range.

These recipes use the [regression](regression.md) lag, rolling, smoothing,
calendar and transform options. They keep raw target units throughout.
For a promotion calendar, supply `known=("promo",)`, a `known_at` column with
the date when each promotion was known, and promo values through the last
forecast date. The same rules for release dates, past measurements and static
labels apply to training and prediction.

The Poisson law fixes conditional variance equal to the mean. These paths
omit parameter uncertainty and shared shocks across series. Check
held-out coverage, especially for excess zeros or large spikes. Compare
intermittent-demand baselines when sales are infrequent.
