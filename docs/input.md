# Bring your own data

The same panel works with `predict`, `run`, `auto_forecast` and `probabilistic`.
Use a pandas DataFrame or a file with dates in `ds`, numeric observations
in `y`, and a text `unique_id` for each series. Omit `unique_id` for a single
series. Use `available_at` for delayed observations. If you supply known future
features, include their values through the forecast horizon. Add `known_at`, the
time at which each row's features were known, if they arrived later than the
first date of the table. Falak then keeps a backtest from using them too early.
Without it, they count as planned from the start, as a calendar of holidays
is. Always add it for forecasts of others, such as the weather: measured
weather in the past rows would make a backtest look too good.
Weights are numbers. Features can also be words, which become one input per
word, or `True` and `False`, which count as 1 and 0. A blank feature in a past
row takes the value before it, with a warning. Blanks before the first value
take that first value, and a test on past dates before it stops with an error.
If the file has typing mistakes, repeated rows or numbers stored as text,
[clean it first](cleaning.md).

## Rename columns once

```python
import pandas as pd
from falak_ml import forecast

sales = pd.DataFrame({
    "sku": ["001"] * 42,
    "day": pd.date_range("2025-01-01", periods=42),
    "units": [10, 12, 11, 13, 14, 20, 18] * 6,
})
data = forecast.read_data(
    sales, columns={"sku": "unique_id", "day": "ds", "units": "y"}
)
run = forecast.run(data, horizon=2, windows=3)
print(run.leaderboard)
print(run.future[["unique_id", "ds", "model", "prediction"]])
```

The mapping goes from source names to forecast fields. CSV identifiers like
`001` and `NA` retain their spelling. If a reader has already converted an ID
to an integer, load it again as text at the source. Forecasts check timestamps,
row uniqueness, the calendar and feature availability after mapping. Use
`run_independent` for series on different calendars.

## Pick a file format

Every function that takes data also takes a path. The suffix selects the
format, and an unknown suffix is read as CSV.

| Suffix | Format | Install |
| --- | --- | --- |
| `.csv`, `.tsv`, `.txt` | Text with commas, tabs, semicolons or bars between the fields | |
| `.json` | A list of records, or one list per column | |
| `.jsonl`, `.ndjson` | One record per line | |
| `.xlsx`, `.xlsm` | Excel workbook | `falak-ml[excel]` |
| `.parquet`, `.pq`, `.arrow`, `.ipc`, `.feather` | Columnar table | `falak-ml[columnar]` |

Text can be in any encoding that Excel writes, and its suffix can also end in
`.gz`. For a workbook with several sheets, pass its name or position, such as
`forecast.read_data("sales.xlsx", sheet="2025")`.
Format Excel ID cells as text to keep leading zeros.

The first row has to hold the column names. If a title stands above them, or a
sheet holds several tables below each other, `read_data` stops and names each
table and its row. Put each one into a sheet or file of its own.

## Read a file from the web

An `http://` or `https://` address works like a file path and needs no extra.
The command `falak-ml auto` takes one too. The address must lead to the file
itself, not to a page that shows it.

```python
address = "https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main"
daily = forecast.read_data(f"{address}/examples/daily.csv")
print(daily.head(3).to_string(index=False))
```

```text
unique_id         ds  y
     east 2025-01-06 47
     west 2025-01-06 90
     east 2025-01-07 56
```

## Read and save in cloud storage

Install `falak-ml[cloud]` and your provider's
[fsspec driver](https://filesystem-spec.readthedocs.io/en/latest/api.html#other-known-implementations):
`s3fs` for Amazon S3, `gcsfs` for Google Cloud or `adlfs` for Azure. URLs then
work wherever a file path does, including `save` and `load`. The driver finds
your credentials. This example uses the in-memory driver.

```python
sales.rename(columns={"sku": "unique_id", "day": "ds", "units": "y"}).to_csv(
    "memory://shop/sales.csv", index=False
)
predictor = forecast.Predictor(horizon=2).fit("memory://shop/sales.csv")
predictor.save("memory://shop/model.zip")
restored = forecast.Predictor.load("memory://shop/model.zip")
print(restored.predict())
```

A save first writes a temporary local file. It uploads only a complete one.

## Query a database

Pass an open Python DB-API connection. Bind values through the driver's
placeholder syntax. The result must fit in memory. Falak closes the cursor
and leaves the connection and transaction with you.

```python
import contextlib
import sqlite3

with contextlib.closing(sqlite3.connect(":memory:")) as connection:
    sales.to_sql("sales", connection, index=False)
    observations = forecast.read_query(
        "SELECT sku AS unique_id, day AS ds, units AS y "
        "FROM sales WHERE sku = ? ORDER BY day",
        connection,
        params=("001",),
    )
print(forecast.predict(observations, horizon=2))
```

## Parquet, Arrow and Polars

Run `python -m pip install "falak-ml[columnar]"`. Pass a Parquet or Arrow IPC
file (Feather V2), PyArrow Table or RecordBatch, or a Polars DataFrame or
LazyFrame directly. These inputs are materialized in memory before fitting.
For large inputs, filter or aggregate upstream, for example with a Polars lazy
query.

```python
import pathlib
import tempfile
import polars as pl

with tempfile.TemporaryDirectory() as directory:
    path = pathlib.Path(directory) / "sales.parquet"
    data.to_parquet(path, index=False)
    panel = pl.scan_parquet(path).filter(pl.col("unique_id") == "001")
    predictions = forecast.predict(panel, horizon=2)
    forecast.to_polars(predictions).write_parquet(path.with_name("future.pq"))
    print(forecast.to_arrow(predictions).schema)
```

The export helpers preserve the table columns and omit the pandas index
and `DataFrame.attrs`. The CLI accepts the same file extensions.

```bash
falak-ml forecast-panel sales.parquet --horizon 2 --windows 3 --output sales-run
```
