# Choose a quality preset

## Start with a pretrained model

Four presets put a [Chronos-3](chronos.md) model in the lead. It has already
learned from many public series, so it needs no training on yours.

| Preset | Leader | Challengers | Download |
| --- | --- | --- | --- |
| `pretrained_fast` | Mini | Last value and seasonal repeat | 93 MB |
| `pretrained` | Small | Last value and seasonal repeat | 311 MB |
| `pretrained_ensemble` | Small | Every model of `high_quality` | 311 MB |
| `best` | Base, or large with a GPU | Every model of `high_quality`, on up to five past dates | 0.9 or 3 GB |

Start with `pretrained_fast` on a laptop. Larger models are slower and a few
percent more accurate on public benchmarks. A panel is read in one pass, so
related series inform each other. `best` still works without the `chronos`
extra, with sample weights or with lead-specific inputs, but then only compares
the models it trains. A saved predictor keeps the model ID, not its weights.

A few past dates say little about which model is best, and picking the lowest
error often replaces a strong pretrained model with a lucky one. So these
presets keep `chronos` unless the past dates show with 90% confidence that the
blend is better. That takes at least three dates, and each one scores a blend
fitted on the others. On 20 public datasets, always switching to the best past
blend raised the later error by about 4%, and this rule kept Chronos-3 small
every time. `leaderboard()` still shows every
candidate. Pass `prefer="name"` to `fit`, `fit_quantiles` or `auto_quantiles` to protect
one of your own candidates in the same way.

```sh
python -m pip install "falak-ml[chronos]"
```

```python
import pandas as pd
from falak_ml import forecast

history = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=56),
    "y": [12 + day // 7 + (day % 7 == 5) * 4 for day in range(56)],
})
fitted = forecast.Predictor(horizon=7).fit(history, preset="pretrained")
print(fitted.leaderboard())
print(fitted.predict())

ranges = forecast.Predictor(horizon=7).fit_quantiles(
    history, preset="pretrained", quantiles=(0.1, 0.5, 0.9)
)
print(ranges.future)
```

`high_quality` itself learns from your data alone and downloads nothing. Add
`pretrained=True` to let Chronos-3 small take part. That is another way to write
`preset="pretrained_ensemble"`, so both give the same forecasts:

```python
plan = forecast.Predictor(horizon=7)
option = plan.candidates(history, preset="high_quality", pretrained=True)
assert "chronos" in option
assert set(option) == set(plan.candidates(history, preset="pretrained_ensemble"))
```

Known inputs reach the model when you declare them with `known`. The provider
trained on public datasets, so score it on data of your own.

## Train on your own data

The three quality presets compare statistical models fitted separately to
each series with regressions trained across all series. Start with
`medium_quality` for a smaller comparison. Use `high_quality` to try
more expensive local models and a second direct model. Use
`best_quality` to adjust validation depth and retraining frequency to the
released history. The names describe the search settings. Check the
scores on later data to decide which forecast to deploy.

Boosted trees learn from the kind of error that you rank by: with
`metric="mae"`, `"mase"` or `"wape"` they predict the median instead of the
mean, so a few very large values pull them less.

```python
import pandas as pd
from falak_ml import forecast

history = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=56),
    "y": [12 + day // 7 + (day % 7 == 5) * 4 for day in range(56)],
})
plan = forecast.Predictor(horizon=2, freq="D", metric="mae", direction_penalty=2)
choices = plan.candidates(history, preset="best_quality")
assert "direct_ridge" in choices
plan.fit(history, preset="best_quality", exclude=["auto_ets"])
assert plan.validation_predictions().origin.nunique() == 5
print(plan.leaderboard())
```

| Candidate | `medium_quality` | `high_quality` and `best_quality` |
| --- | --- | --- |
| Baselines | Last value and seasonal repeat | Same |
| ETS | Additive trend | Automatic model selection |
| Theta | Standard | Dynamic optimized |
| Pooled regression | Ridge, extra trees and histogram boosting | Same, and both kinds of trees with a calendar for weekly data without known inputs |
| Separate regressions per lead | Ridge | Ridge and histogram boosting |

A direct model fits one estimator per forecast lead. Falak includes these
models only for horizons longer than one step and when enough history
remains after accounting for reporting delays. The other pooled regressions
use recursive prediction by default and stack leads when you declare past
or lead-specific inputs. The seasonal baseline needs a full period.
Local models need at least four released observations for ETS and Theta,
and drop out entirely with sample weights or lead-specific inputs.

Automatic ETS and Theta learn from the latest 2,500 periods of each series, or
from three seasonal cycles if those are longer. On nine long public datasets,
with 4,600 to 67,000 periods, ETS then trained eight times faster and was as
accurate on average, and Theta was more accurate, because an old trend no longer
bends its line. For another limit, pass `forecast.auto_ets(period=24,
max_history=10_000)` as your own candidate.

## Validation schedule

`best_quality` uses [automatic windows](predictor-validation.md) by default.
The other presets use three, or fewer if a
[short series](short-items.md#compare-models-when-some-series-are-short)
would rule out some of their models. You can override either choice with
`windows=`, explicit cutoffs or a tuning suffix. For `best_quality`,
`validation_refit="auto"` is also the default. Five validation dates yield
an interval of two, so the pooled models train at dates one, three and
five. All dates use the observations released by then. Each date counts
once across series. A staggered predictor applies the same rules within
each group.

## Set a time limit

`fit(history, preset="high_quality", time_limit=120)` starts no further model
after two minutes of validation. A model that is already running can finish,
and calibration and the final fits come on top. With a limit, a preset tries
the models that learn from all series at once and the simple ones first, and
those that search over many settings in every series last. Your own `models`
keep your order. A warning names the models that were not tried, and
`search_report` holds the count. The order of the leaderboard and the result of
a search that finishes in time stay the same as without a limit.

## Customize the comparison

The [AutoGluon quality presets](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/configs/predictor_presets.py)
inspired these choices. Falak uses its own model recipes and validation
windows. None of the three quality presets downloads weights or requires
a neural backend, unless you pass `pretrained=True`. To include a neural model or an explicit checkpoint,
edit the mapping from `candidates` and pass it as `models` to `fit`.
With a custom mapping, specify `windows="auto"` and
`validation_refit="auto"` explicitly to retain the automatic schedule.
See [neural predictors](predictor-neural.md) and
[portfolio tuning](predictor-portfolio.md) for more options.
