# Score a saved forecast

Use the `forecast` extra to produce a CSV or serve a model to another program
on your computer. Both commands open a [portable regression](persistence.md)
once and forecast from its saved origin. They never refit or update the model.

## Save a model

This example fits daily demand for one shop with a promotion schedule. The
forecast starts on February 15, the first day after the final observation.

```python
import pandas as pd

from falak_ml import forecast

history = pd.DataFrame({
    "unique_id": "001",
    "ds": pd.date_range("2025-01-01", periods=45),
    "promo": [i % 2 for i in range(45)],
    "known_at": "2024-12-20",
    "y": [30 + i // 7 + 10 * (i % 2) for i in range(45)],
})
fitted = forecast.fit_regression(
    history, forecast.regression(strategy="stacked"), horizon=[1, 3],
    known=["promo"],
)
forecast.save_regression(fitted, "shop.falak")
```

## Score a CSV

Generate the exact dates and IDs the model expects. For this model only leads
1 and 3 appear. Add the scheduled values and their actual release timestamps
in the blank columns.

```sh
python -m falak_ml.forecast.serving template shop.falak --output future.csv
```

The completed `future.csv` should look like this.

```csv
unique_id,ds,promo,known_at
001,2025-02-15,0,2025-02-14
001,2025-02-17,1,2025-02-14
```

```sh
python -m falak_ml.forecast.serving predict shop.falak \
  --future future.csv --output predictions.csv
```

Both commands require a new output path. Set `--horizon N` on both commands to
select leads up to period N. Recursive models can also forecast beyond their
saved horizon when the features allow it. Omit `--future` for models without
known covariates.

Every requested ID and date must appear exactly once. Keep IDs as text to
preserve leading zeros. Supply all known features as finite numbers, with
`known_at` strictly before the forecast origin. Leave out target values and
other columns. Timestamps use UTC. Output columns are `unique_id`, `ds`,
`origin`, `horizon` and `prediction`.

## Serve the same model locally

```sh
python -m falak_ml.forecast.serving serve shop.falak --port 8765
```

In another terminal, check readiness and send a forecast request.

```sh
curl -fsS http://127.0.0.1:8765/health
curl -fsS http://127.0.0.1:8765/predict -H 'Content-Type: application/json' \
  --data '{"horizon":1,"future":[
    {"unique_id":"001","ds":"2025-02-15","promo":0,"known_at":"2025-02-14"}
  ]}'
```

The JSON response contains a `predictions` array with the same fields as the
CSV. The optional `horizon` defaults to the saved horizon. Send `{}` when the
model needs no future covariates and the default horizon is appropriate.
Ctrl+C stops the server.

Use this single-request-at-a-time server on a trusted machine. Any local
process can request predictions. It binds only to `127.0.0.1`, validates the
Host header and rejects requests with an Origin header. It has no
authentication or TLS. Keep the port local and do not forward it.

The server accepts uncompressed UTF-8 JSON with Content-Length up to 1 MiB.
Limits are 1,024 periods, 10,000 ID-period combinations (counting skipped
leads), 10,000 input rows and 256 characters per ID. Connections close after
five idle seconds or 30 seconds total. Closing a socket does not cancel a
running calculation. Use CSV for larger jobs. HTTP errors include a short
`error` message. Check request formatting for 400, size for 413, content type
for 415 and the forecast grid, features and release times for 422.
