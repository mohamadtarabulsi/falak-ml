# SPDX-License-Identifier: SUL-1.0
"""Tests how a panel reads numbers and explains the cells it refuses."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _table(count=40):
    """Returns one daily series with a planned input."""
    day = np.arange(count)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=count),
            "y": 10.0 + day % 7 + 3 * (day % 5 == 0),
            "promo": (day % 5 == 0).astype(float),
            "known_at": "2024-12-01",
        }
    )


def _backtest(table):
    models = {"m": forecast.regression(lags=(1, 7), windows=())}
    return forecast.backtest(
        table, models, horizon=3, windows=2, known=("promo",)
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("y", "1,002", "not '1,002'. forecast.clean_data reads"),
        ("y", True, "y requires finite numeric values, not True"),
        ("y", np.inf, "not inf"),
        ("promo", "sale", "promo requires finite numeric values, not 'sale'"),
        ("promo", None, "but 1 of 40 rows are blank. Fill them in, or see"),
        ("promo", np.nan, "but 1 of 40 rows are blank"),
    ],
)
def test_errors_show_the_cell(field, value, message):
    """Name the first wrong cell, or count the blank ones."""
    table = _table()
    if not isinstance(value, float):
        table = table.astype({field: object})
    table.loc[20, field] = value
    with pytest.raises(ValueError, match=message) as found:
        _backtest(table)
    # Only text in y can be repaired by the function the message names.
    assert ("clean_data" in str(found.value)) == (value == "1,002")


@pytest.mark.parametrize("kind", [bool, "boolean"])
def test_yes_or_no_inputs_count_as_one_and_zero(kind):
    """A comparison such as weekday >= 5 works as a planned input."""
    table, plan = _table().iloc[:-3], _table().iloc[-3:].drop(columns="y")
    flags = table.astype({"promo": kind})
    pd.testing.assert_frame_equal(_backtest(flags), _backtest(table))
    models = {"m": forecast.regression(lags=(1, 7), windows=())}

    def ahead(rows, future):
        predictor = forecast.Predictor(3, known=["promo"])
        return predictor.fit(rows, models, windows=2).predict(future)

    pd.testing.assert_frame_equal(
        ahead(flags, plan.astype({"promo": kind})), ahead(table, plan)
    )
    pytest.importorskip("polars")
    columns = [
        forecast.fit_polars(
            forecast.to_polars(rows), horizon=3, lags=[1, 7], known=["promo"]
        ).predict(future=forecast.to_polars(plan))["prediction"]
        for rows in (flags, table)
    ]
    assert columns[0].equals(columns[1])
    if kind == "boolean":
        flags.loc[4, "promo"] = pd.NA
        with pytest.raises(ValueError, match="1 of 37 rows are blank"):
            _backtest(flags)


def test_a_mark_chooses_the_rows_to_learn_from():
    """True and False weigh one and zero, so a comparison is enough."""
    table = _table().drop(columns=["promo", "known_at"])
    mark = table["ds"] >= "2025-01-15"
    results = [
        forecast.fit_regression(
            table.assign(cost=weight), horizon=2, sample_weight="cost"
        ).predict()
        for weight in (mark, mark.astype(float), 1.0)
    ]
    pd.testing.assert_frame_equal(results[0], results[1])
    assert (results[0]["prediction"] != results[2]["prediction"]).all()


def test_a_csv_file_needs_one_and_zero(tmp_path):
    """The words True and False are text there."""
    table, path = _table(), tmp_path / "sales.csv"
    table.to_csv(path, index=False)
    pd.testing.assert_frame_equal(_backtest(path), _backtest(table))
    table.astype({"promo": bool}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="numeric values, not 'True'"):
        _backtest(path)
