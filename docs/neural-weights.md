# Give costly forecasting errors more weight

Use `sample_weight` in a [neural fit](neural.md) when two errors of the same
size carry different costs. For example, suppose Friday staffing errors
cost three times as much as errors on other days. The schedule is known
before sales arrive.

## One store

Run these examples from the repository root with PyTorch and the forecast
extra installed. The weight column is a training input. You can drop it
for prediction.

```python
import pandas as pd

from falak_ml import forecast

data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
data["cost"] = 1.0 + 2.0 * data.ds.dt.day_of_week.eq(4)
east = data.loc[data.unique_id.eq("east"), ["ds", "y", "cost"]]
recipe = forecast.neural(
    "gru", context=21, block_size=7, epochs=8, validation_windows=2
)
store = recipe.fit(east, sample_weight="cost")
print(store.predict(east[["ds", "y"]], horizon=7))
```

## Several stores in one fit

Continue with the same data. Suppose the west store also incurs twice the
cost per error. Its Friday targets now have six times the weight of an
ordinary day at the east store.

```python
data.loc[data.unique_id.eq("west"), "cost"] *= 2
pooled = recipe.fit(data, sample_weight="cost")
report = pooled.training
print(report.best_epoch, report.validation_mae[report.best_epoch - 1])
print(pooled.predict(data.drop(columns="cost"), horizon=7))
```

Use a separate numeric column with a finite, nonnegative value on every
retained history row. Falak matches weights by series and timestamp. A
weight must be available with its target. Deriving it from future sales
would leak information. Provide the same weights when resuming a training
checkpoint. Future rows need no weights.

## Select an epoch with a separate validation panel

Keep the final two weeks in a separate table. Suppose Friday costs matter
during training, but validation should emphasize weekends. Use independent
weight columns for the two objectives.

```python
split = data.ds.max() - pd.Timedelta(13, "D")
train = data.loc[data.ds < split].copy()
validation = data.loc[data.ds >= split].drop(columns="cost")
validation["priority"] = 1.0 + validation.ds.dt.day_of_week.ge(5)
selected = recipe.fit(
    train,
    sample_weight="cost",
    validation_data=validation,
    validation_weight="priority",
)
print(selected.training.validation_mae)
print(selected.predict(data.drop(columns="cost"), horizon=7))
```

- Use the same IDs, features and static values in both tables. Histories
  may start on different dates. Every series must end together. Validation
  starts one period later and needs exactly
  `validation_windows * block_size` dates per series. For a shifted model,
  include `output_chunk_shift` additional dates at the start of validation.
  Those bridge dates receive no score.
- Release all training labels strictly before the first validation issue.
  At each issue, only earlier released observations can enter the context.
  Delayed validation labels can require recursive predictions through a gap.
  Shifted models need timely history. Supply `known_at` strictly before
  each issue for all covariates needed through the end of its block.
- Only training windows supply gradients. Validation MAE controls epoch
  selection, early stopping and any plateau schedule. Omitting
  `validation_weight` gives every held-out target equal weight, even
  with weighted training. Without `validation_data`, the usual internal
  split uses `sample_weight` in both periods.
- All validation labels must arrive before deployment. Include validation
  observations in the prediction history and keep a later test period
  for evaluating the selected model. If you transform your inputs before
  fitting, learn the transformation on training history only.

The same arguments work with `recipe.training_dataset()`. Validation
examples stay outside the selectable training windows. Resuming training
requires the same split, inputs and weights.

## Give every series the same influence

A series with ten times more rows supplies about ten times more training
windows, so it counts about ten times as much. Divide by the number of
windows to let each series count once. Continue with the data above and
suppose that the west store opened 60 days before the end.

```python
new = data.groupby("unique_id").cumcount(ascending=False) < 60
panel = data[data.unique_id.eq("east") | new].drop(columns="cost")
direct = forecast.neural("gru", context=21, block_size=7, epochs=8)
rows = panel.groupby("unique_id")["y"].transform("size")
panel["share"] = 1 / (rows - direct.context - direct.block_size + 1)
balanced = direct.fit(panel, sample_weight="share")
print(balanced.predict(panel.drop(columns="share"), horizon=7))
```

With `stride` above 1 or `max_samples_per_ts`, divide by the windows that
are left. If a series already has a cost column, multiply the two.

The internal split of `validation_windows` would use the same weights and let
the short series choose the epoch, although every series holds out the same
number of dates. Pass `validation_data` instead, as shown above. Its dates
count equally when `validation_weight` is left out. That score is in
original units, so a series with large values still counts more. To change
that, set `validation_weight` to one divided by the average level of each
series.

## How weights affect the fit

- **Training** uses the model's usual loss for each target and lead. A date
  can be scored several times across overlapping training windows. Each
  occurrence receives that date's weight. Quantile models average losses
  across levels first. Weights are normalized across all scored occurrences
  in active windows, so multiplying them all by the same positive constant
  preserves their relative influence even in small batches.
- **Zero weight** excludes that target's loss. Falak skips entire windows
  of zero-weight labels. The observation still participates in later
  contexts, scaling and autoregressive training. Use valid observations
  even on zero-weight dates.
- **Validation** chooses the best epoch and controls early stopping by
  weighted MAE in original units. Errors of 4 and 12 with weights 3 and 1
  give `(3 × 4 + 1 × 12) / (3 + 1) = 6`. Falak pools all held-out dates
  and series, leaving out any gap before an origin. Training and validation
  each require positive weight on at least one scored target. They use
  separate denominators.

The weights belong to this fit. Later evaluation uses the metrics you
choose. Reserve a separate test period to measure performance after
selecting an epoch.
