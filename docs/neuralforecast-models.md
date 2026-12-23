# Train a NeuralForecast architecture

Falak has its own [neural networks](neural.md) and [pretrained
models](pretrained.md). For anything else, `neuralforecast_model` trains any of
the 34 architectures in [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast/docs/capabilities/overview.html)
on the same backtest as your other candidates. That adds iTransformer, TimesNet,
TimeXer, TimeMixer, xLSTM, Informer, Autoformer, FEDformer, SOFTS, KAN and
StemGNN, among others. Install it with
`python -m pip install "falak-ml[neuralforecast]"`.

## Compare two networks with a seasonal baseline

```python
from falak_ml import forecast

data = "examples/daily.csv"
models = {
    "itransformer": forecast.neuralforecast_model(
        "iTransformer", input_size=21, max_steps=20, hidden_size=16, d_ff=32
    ),
    "nhits": forecast.neuralforecast_model(
        "NHITS", input_size=21, max_steps=20
    ),
    "weekly": forecast.seasonal(7),
}
predictor = forecast.Predictor(7).fit(data, models, windows=2)
print(predictor.leaderboard()[["model", "mae"]])
print(predictor.predict())
```

The options after the name are the architecture's own arguments. `max_steps` is
the number of training batches. One network learns from every series and trains
again at each forecast date, so start small. `input_size` is the number of past
steps the network reads and defaults to three times the horizon.

## Forecast quantiles

```python
bands = forecast.auto_quantiles(
    data,
    {
        "nhits": forecast.neuralforecast_quantiles(
            "NHITS", quantiles=(0.1, 0.5, 0.9), input_size=21, max_steps=20
        ),
        "weekly": forecast.baseline_quantiles(
            "seasonal_naive", period=7, quantiles=(0.1, 0.5, 0.9)
        ),
    },
    horizon=7,
    windows=2,
)
print(bands.predict_quantiles().head(3))
```

The network trains on the pinball loss for the levels you ask for. Each level is
a separate output, so Falak sorts any that cross. DeepNPTS and TimeLLM train
only on point losses and raise an error here.

## Inputs, series length and saving

- Known features go to the network as future inputs, or as past inputs for
  TimeXer. Name constant ones in `static=("area",)`. An architecture that cannot
  read a feature raises an error in place of dropping it.
- With `Predictor`, series can start on different dates. They have to end
  together. `run`, `backtest` and `predict` need the same dates in every series.
- `validation=14` holds out the last 14 steps of each series. Pair it with
  `early_stop_patience_steps`.
- `device="gpu"` or `"auto"` trains on one GPU.
- `save()` keeps the recipe, and the network trains again when you ask for a
  forecast on new data. Falak's own networks keep their weights.

xLSTM also needs the `xlstm` package. TimeLLM downloads a language model. HINT
reconciles a hierarchy around another network, so use
[reconciliation](reconciliation.md) for that.
