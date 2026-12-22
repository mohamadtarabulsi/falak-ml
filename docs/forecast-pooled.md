# One model trained across workers

Use `forecast.distributed_model` when many series share a calendar and you
want one set of trees to learn from all of them. Install `falak-ml[pooled]` on
the client and workers. Each worker must be able to reach its peers over TCP.
Run this example as a Python file from the repository root.

```python
from distributed import Client
from falak_ml import forecast


def main():
    with Client(n_workers=2, threads_per_worker=2) as client:
        trees = forecast.distributed_model(client, partitions=2)
        result = forecast.predict(
            "examples/daily.csv", {"trees": trees}, horizon=7
        )
        print(result)


if __name__ == "__main__":
    main()
```

The client validates the panel and partitions complete series together.
Workers compute lagged features, then LightGBM fits one pooled regressor.
Each step feeds the last prediction into the next feature vector. Pass
`estimator=` with a `lightgbm.dask.DaskLGBMRegressor` for custom parameters.
For series of very different scales, try [mixing training
rows](distributed-mix.md) with `mix_rows=True`. Keep the synchronous
client open until forecasting finishes.

The input panel and results must fit in client memory. For a separate
model per ID or different calendars, use [independent fits](independent.md).
Small panels usually run faster with [local regression](regression.md).
