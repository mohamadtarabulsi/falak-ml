# SPDX-License-Identifier: SUL-1.0
"""Exercises panel ingestion from Arrow, Polars, files, and SQL."""

import contextlib
import pathlib
import sqlite3
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _tables


def _frame() -> pd.DataFrame:
    """Returns a pair of series with IDs sensitive to type inference."""
    dates = pd.date_range("2024-01-01 01:00:00.000000009", periods=8)
    return pd.DataFrame(
        {
            "unique_id": ["001"] * 8 + ["NA"] * 8,
            "ds": dates.append(dates),
            "y": range(16),
        }
    )


def _forecast(source: object) -> pd.DataFrame:
    """Runs the same estimator through every ingestion path."""
    return forecast.predict(
        source, {"baseline": forecast.model("naive")}, horizon=2
    )


def test_files_and_tables(tmp_path: pathlib.Path) -> None:
    """Preserves IDs, timestamps and predictions across columnar formats."""
    pytest.importorskip("pyarrow")
    frame = _frame()
    parquet = tmp_path / "observations.pq"
    ipc = tmp_path / "observations.arrow"
    frame.to_parquet(parquet, index=False)
    frame.to_feather(ipc)
    table = forecast.to_arrow(frame)
    expected = _forecast(frame)
    assert list(expected["unique_id"].unique()) == ["001", "NA"]
    for source in (parquet, ipc, table, table.to_batches()[0]):
        pd.testing.assert_frame_equal(_forecast(source), expected)
        pd.testing.assert_frame_equal(forecast.read_data(source), frame)
    pd.testing.assert_frame_equal(
        forecast.read_data(forecast.to_arrow(expected)), expected
    )


def test_polars() -> None:
    """Collects lazy inputs and round trips forecasts without row indices."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("polars")
    frame = _frame()
    polars = forecast.to_polars(frame)
    expected = _forecast(frame)
    for source in (polars, polars.lazy()):
        pd.testing.assert_frame_equal(_forecast(source), expected)
    pd.testing.assert_frame_equal(
        forecast.read_data(forecast.to_polars(expected)), expected
    )


def test_arrow_precision() -> None:
    """Keeps large nullable integers exact until validation."""
    arrow = pytest.importorskip("pyarrow")
    table = arrow.table(
        {"ds": ["2024-01-01", "2024-01-02"], "y": [2**53 + 1, None]}
    )
    assert forecast.read_data(table)["y"].iloc[0] == 2**53 + 1
    with pytest.raises(ValueError, match="precision"):
        forecast.prepare(table)
    with pytest.raises(ValueError, match="distinct"):
        forecast.read_data(table.rename_columns(["y", "y"]))


def test_lists_can_be_compared(tmp_path: pathlib.Path) -> None:
    """Cells with lists would take minutes to compare one by one."""
    pytest.importorskip("pyarrow")
    scores = [[count, 2 * count] for count in range(8)] * 2
    frame = _frame().assign(scores=scores, turns=[{"last": [1]}] * 15 + [None])
    frame["photo"] = [{"bytes": b"cat", "path": "cat.png"}] * 16
    frame.to_parquet(tmp_path / "chats.parquet")
    plain = frame.drop(columns=["ds", "photo"])
    plain.to_json(tmp_path / "chats.json", orient="records")
    for name in ("chats.parquet", "chats.json"):
        found = forecast.read_data(tmp_path / name)
        assert found["scores"].tolist() == [tuple(pair) for pair in scores]
        assert found["scores"].nunique() == 8
        assert found["turns"].tolist() == [(("last", (1,)),)] * 15 + [None]
    photos = forecast.read_data(tmp_path / "chats.parquet")["photo"]
    assert set(photos) == {b"cat"}


def test_arrow_dates_in_pandas() -> None:
    """Dates from read_parquet(dtype_backend="pyarrow") work everywhere."""
    pytest.importorskip("pyarrow")
    frame = _frame().assign(ds=lambda rows: rows["ds"].dt.floor("s"))
    arrow = frame.astype({"ds": "timestamp[us][pyarrow]"})
    models = {"naive": forecast.model("naive")}
    for call in (forecast.run, forecast.backtest):
        want, got = (
            call(table, models, horizon=2, windows=2, freq="D")
            for table in (frame, arrow)
        )
        if call is forecast.run:
            want, got = want.future, got.future
        pd.testing.assert_frame_equal(got, want)
    local = arrow["ds"].dt.tz_localize("America/New_York")
    read = forecast.read_data(arrow.assign(ds=local))["ds"]
    assert str(read.dt.tz) == "America/New_York"
    assert not isinstance(read.dtype, pd.ArrowDtype)


def test_arrow_numbers_in_pandas() -> None:
    """Numbers come back exact, and tools that round them work."""
    pytest.importorskip("pyarrow")
    large = 2**53 + 1
    blank = pd.DataFrame({"id": [large, None], "size": [1.5, None]})
    blank["id"] = pd.array([large, None], "int64[pyarrow]")
    read = forecast.read_data(blank.astype({"size": "double[pyarrow]"}))
    assert read["id"].dtype == "Int64" and read["id"][0] == large
    assert read["size"].dtype == float and read["size"].isna()[1]
    twice = pd.concat([read, blank[["id"]]], axis=1)
    with pytest.raises(ValueError, match="distinct"):
        forecast.read_data(twice)
    dates = pd.date_range("2025-01-01", periods=70)
    frame = pd.DataFrame({"ds": dates, "y": np.arange(70) % 7 + 1.5})
    arrow = frame.astype({"y": "double[pyarrow]"})
    want, got = (
        forecast.can_predict(table, horizon=7, times=False)
        for table in (frame, arrow)
    )
    pd.testing.assert_frame_equal(got.table, want.table)


def test_query() -> None:
    """Binds driver parameters and leaves ownership with the caller."""
    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE sales (sku TEXT, date TEXT, qty INTEGER)")
        conn.executemany(
            "INSERT INTO sales VALUES (?, ?, ?)",
            [
                ("NA", "2024-01-01", 1),
                ("001", "2024-01-01", 2),
                ("001", "2024-01-02", 3),
            ],
        )
        rows = forecast.read_query(
            "SELECT * FROM sales WHERE sku = :sku",
            conn,
            params={"sku": "001"},
            columns={"sku": "unique_id", "date": "ds", "qty": "y"},
        )
        assert _forecast(rows)["prediction"].tolist() == [3, 3]
        assert conn.in_transaction
        result = forecast.read_query(
            "SELECT ? AS y UNION ALL SELECT NULL", conn, params=(2**53 + 1,)
        )
        assert result.iloc[0, 0] == 2**53 + 1
        assert result.iloc[1, 0] is None
        with pytest.raises(ValueError, match="distinct"):
            forecast.read_query("SELECT 1 AS y, 2 AS y", conn)
        with pytest.raises(ValueError, match="returning rows"):
            forecast.read_query("CREATE TABLE empty (value INTEGER)", conn)


def test_mapping() -> None:
    """Requires a one-to-one schema on the resulting frame."""
    frame = _frame()
    result = forecast.read_data(frame, columns={"ds": "date"})
    assert "date" in result and "ds" in frame
    for invalid in ({"y": "ds"}, {"z": "y"}, {"y": " "}, [1]):
        with pytest.raises(ValueError):
            forecast.read_data(frame, columns=invalid)
    with pytest.raises(ValueError, match="DataFrame"):
        forecast.read_data(object())
    with pytest.raises(ValueError, match="DataFrame"):
        forecast.to_arrow(object())


def test_missing_package() -> None:
    """Shows an actionable installation hint for optional readers."""
    with mock.patch.object(
        _tables.importlib, "import_module", side_effect=ImportError
    ):
        with pytest.raises(ImportError, match="columnar"):
            forecast.read_data("input.parquet")
        pd.testing.assert_frame_equal(forecast.read_data(_frame()), _frame())
