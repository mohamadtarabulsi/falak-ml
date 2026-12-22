# Train an XGBoost, LightGBM or PyTorch classifier

[train_optional.py](../examples/train_optional.py) fits a binary classifier
on CPU. It evaluates the model on later observations, compares it with the
training prevalence, then fits a fresh model on the entire labeled history
for future decisions. Models stay in memory and the script prints JSON.

## Run an example

From a checkout, create a separate environment with the locked training
dependencies. The commands below use `uv`, Python 3.11 and Linux x86-64.

```sh
uv sync --locked --extra train --extra test --python 3.11
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Install just the backend you want. Each pair of commands runs independently
after setup. The CPU builds keep the examples usable without a GPU.

```sh
uv pip install xgboost-cpu==3.2.0
python examples/train_optional.py --model xgboost

uv pip install lightgbm==4.7.0
python examples/train_optional.py --model lightgbm

uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python examples/train_optional.py --model torch
```

The backend pins describe the reference run. They are separate from the
package lock. Run the script with the activated Python, as a subsequent
`uv sync` can remove packages installed separately. For another platform,
choose compatible wheels from [XGBoost](https://xgboost.readthedocs.io/en/stable/install.html),
[LightGBM](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)
or [PyTorch](https://pytorch.org/get-started/locally/).

## Interpret the output

The included [84-row synthetic history](../examples/observations.csv) starts
with 28 training days. Eight seven-day windows supply 56 test predictions.
Each fold excludes outcomes ending at or after its first decision. Every
held-out row receives the same weight in the pooled Brier score, the mean
squared error of the event probabilities. Lower values indicate smaller
errors. A constant probability estimated anew on each training fold scores
0.264081.

| Classifier | Brier score |
| --- | ---: |
| XGBoost | 0.266169 |
| LightGBM | 0.260629 |
| PyTorch | 0.212480 |

These values check the example wiring. The test sample is small and synthetic.
Even the XGBoost fit scored worse than the constant predictor here. Scores
can vary by backend version and platform. The two probabilities under
`forecasts` come from the full-history refit and have no observed outcomes
in the example.

## Use your data

Supply the columns described in the [training guide](training.md). History
requires timezone-aware `decision_time`, strictly earlier `available_at`,
`label_end`, numeric inputs and a binary target. Include both classes in
each training window. A future file needs the two input timestamps and the
same features. Its earliest decision must follow the last training label end.

```sh
python examples/train_optional.py --model torch \
  --history local/history.csv --features temperature load_lag_24h \
  --target outage --train-days 90 --test-days 14 --embargo-days 1 \
  --future local/upcoming.csv
```

Omit `--future` with a custom history for evaluation and refit alone. Replace
the feature names and time windows to suit your observations. Build each
lag from measurements available at decision time. See [custom features](features.md)
for publication timestamps and examples.

## How each fit stays separate

The two tree models use their scikit-learn classifiers directly. The PyTorch
adapter builds new weights and an Adam optimizer inside every `fit` call.
A pipeline fits its scaler on the same training rows. The library clones
the whole estimator for each fold and checks the probability columns and
their class order. The wrapper runs inference with gradients disabled.
A fixed seed controls initialization.

Run `python -m pytest -Werror tests/test_optional_models.py` to check the
installed integrations. The test runs each installed model twice, checks
repeatability, and verifies later forecasts. For an absent backend it
checks the installation guidance instead. Install all three to test all fits.
