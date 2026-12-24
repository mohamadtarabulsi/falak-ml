# Compare MLForecast and Darts on the same weeks

Would a model trained on recent demand beat simply repeating last week?
[Run the example](../benchmarks/external_forecasts.py) to compare two forecasts
issued every Monday for the next seven days. Falak ML supplies the
walk-forward splits and scores the predictions. Both forecasting libraries
are optional.

## Run it

From the repository root, use a fresh environment. These commands use the
published Falak ML wheel. The script generates its own data.

```sh
python3.12 -m venv local/venv-forecasts
. local/venv-forecasts/bin/activate
python -m pip install "falak-ml[train]==0.10.0" "darts==0.48.1" \
    "mlforecast==1.1.0" "scikit-learn==1.9.1" "pandas==2.3.3"
python benchmarks/external_forecasts.py
```

These results came from Python 3.12.14, NumPy 2.5.5 and SciPy 1.18.1.

```text
196 held-out days, 28 origins
MLForecast Ridge MAE       2.795
Darts seasonal naive MAE   3.050
Paired MAE difference      -0.255
Approximate 95% interval   [-0.509, +0.012]
```

Ridge averaged 0.255 fewer units of absolute error per day. The interval
includes zero, so this short run leaves the direction of the advantage
uncertain. The comparison covers two model choices on synthetic data and
cannot establish which library is better.

## How each forecast is made

1. Generate 40 weeks of daily demand with a weekday pattern and seeded noise.
   All seven targets in a week share Monday's 00:00 UTC forecast time. Each
   outcome becomes available at 20:00 UTC on its own day.
2. Start with 12 weeks of training history. Each Monday,
   `WalkForwardSplitter` admits only outcomes available before the forecast.
   Fit both models from scratch on that same expanding history.
3. MLForecast fits Ridge with lags of 1, 7 and 14 days. It feeds predictions
   back into the one-day lag as it forecasts the week. Darts
   `NaiveSeasonal(K=7)` repeats the preceding week. Neither model receives
   actuals from the forecast week until the next fit.
4. Check the predicted dates against the held-out dates. Store one
   `training.Prediction` per target day, then pass both evaluations to
   `comparison.paired`. Each day gets equal weight. The reported gap is
   Ridge mean absolute error minus seasonal naive mean absolute error.

The approximate 95% interval resamples two adjacent forecast weeks at a time
using 5,000 circular block bootstrap draws with seed 42. This keeps all seven
horizons from one forecast together. The interval conditions on the fitted
forecasts and assumes roughly stationary loss differences with dependence
captured by two-week blocks.

## Use your own series

Replace `_demand()` in `main()` with a pandas Series named `y` and a
timezone-naive daily date index named `ds`. Use one series with at least 16
complete Monday-to-Sunday weeks. The first 12 weeks train the models and the
interval needs at least four forecast weeks. More history is preferable.

Set `published` to the actual availability times for your outcomes. If the
latest known value is older than Sunday, forecast through the delay and
select the requested dates before scoring. The example rejects mismatched
dates to prevent accidentally comparing forecasts for different days.
