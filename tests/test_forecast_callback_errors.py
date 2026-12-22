# SPDX-License-Identifier: SUL-1.0
"""A refused callback says what it returned and for which series."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pl = pytest.importorskip("polars")

BEFORE = "before_predict must preserve index and columns. It "
AFTER = "after_predict must preserve index. It "
TABLE = "_predict must preserve keys, row order and columns. It "

_TEXT = pd.Series([""]).dtype


def _history():
    dates = pd.date_range("2024-01-01", periods=30)
    parts = [
        pd.DataFrame({"unique_id": key, "ds": dates, "y": base + dates.day % 7})
        for key, base in (("north", 10.0), ("south", 40.0))
    ]
    return pd.concat(parts, ignore_index=True)


def _model(transformed=False):
    model = forecast.regression(
        lags=(1, 7), windows=(), ewm=(), calendar=False, scale=False
    )
    if transformed:
        model = forecast.transform(model, log1p=True, differences=1)
    return forecast.fit_regression(_history(), model, horizon=2)


def _message(model, **hooks):
    with pytest.raises(ValueError) as caught:
        model.predict(**hooks)
    return str(caught.value)


def _blank(values):
    values.loc["south"] = np.nan
    return values


@pytest.mark.parametrize("transformed", [False, True])
@pytest.mark.parametrize(
    ("callback", "text"),
    [
        (
            lambda y: None,
            f"{AFTER}returned None. Return the Series that it received, "
            "with your changes",
        ),
        (
            lambda y: y.to_numpy(),
            f"{AFTER}returned type ndarray. Return the Series that it "
            "received, with your changes",
        ),
        (lambda y: y.iloc[1:], f"{AFTER}returned 1 of 2 rows"),
        (
            lambda y: y.iloc[::-1],
            f"{AFTER}changed the order of the rows or a key such as "
            "unique_id, ds or horizon",
        ),
        (
            _blank,
            "Expected finite after_predict. Missing or unreadable for south "
            "on 2024-01-31",
        ),
        (
            lambda y: y > 0,
            "Expected numeric after_predict with shape (2,). Turn True and "
            "False into 1 and 0",
        ),
        (
            lambda y: y.astype(str),
            "Expected numeric after_predict with shape (2,). The values "
            f"have dtype {_TEXT}",
        ),
    ],
)
def test_after_predict(transformed, callback, text):
    """Transformed and plain regressions share the same check."""
    assert _message(_model(transformed), after_predict=callback) == text


@pytest.mark.parametrize(
    ("callback", "text"),
    [
        (
            lambda rows: None,
            f"{BEFORE}returned None. Return the DataFrame that it received, "
            "with your changes",
        ),
        (lambda rows: rows.iloc[:1], f"{BEFORE}returned 1 of 2 rows"),
        (
            lambda rows: rows.rename(columns={"lag1": "last"}),
            f"{BEFORE}lost lag1. It added last",
        ),
        (lambda rows: rows.assign(promo=1), f"{BEFORE}added promo"),
        (
            lambda rows: rows[["lag7", "lag1"]],
            f"{BEFORE}changed the order of the columns",
        ),
        (
            lambda rows: rows.assign(lag7=[1.0, np.inf]),
            "Expected finite before_predict lag7. Missing or unreadable for "
            "south on 2024-01-31, such as inf",
        ),
        (
            lambda rows: rows.assign(lag7="high"),
            "Expected numeric before_predict lag7 with shape (2,). Missing "
            "or unreadable for north on 2024-01-31, south on 2024-01-31, "
            "such as 'high'",
        ),
    ],
)
def test_before_predict(callback, text):
    """Regressor inputs name the column too."""
    assert _message(_model(), before_predict=callback) == text


@pytest.mark.parametrize("hook", ["before", "after"])
@pytest.mark.parametrize(
    ("callback", "text"),
    [
        (
            lambda rows: None,
            "returned None. Return the DataFrame that it received, with "
            "your changes",
        ),
        (
            lambda rows: rows.lazy(),
            "returned type LazyFrame. Return the DataFrame that it "
            "received, with your changes",
        ),
        (lambda rows: rows.head(1), "returned 1 of 2 rows"),
        (lambda rows: rows.drop("model"), "lost model"),
        (
            lambda rows: rows.reverse(),
            "changed the order of the rows or a key such as unique_id, ds "
            "or horizon",
        ),
        (
            lambda rows: rows.with_columns(model=pl.lit("mine")),
            "changed the order of the rows or a key such as unique_id, ds "
            "or horizon",
        ),
    ],
)
def test_polars_table(hook, callback, text):
    """Polars callbacks keep a table with keys."""
    model = forecast.fit_polars(pl.from_pandas(_history()), horizon=2)
    message = _message(model, **{f"{hook}_predict": callback})
    assert message == f"{hook}{TABLE}{text}"


def test_polars_values():
    """The first unusable value has a series, a date and a column."""
    model = forecast.fit_polars(pl.from_pandas(_history()), horizon=2)

    def blank(name):
        south = pl.col("unique_id") == "south"
        return lambda rows: rows.with_columns(
            pl.when(~south).then(name).alias(name)
        )

    where = "Missing or unreadable for south on 2024-01-31"
    assert _message(model, after_predict=blank("prediction")) == (
        f"Expected finite after_predict. {where}"
    )
    assert _message(model, before_predict=blank("lag7")) == (
        f"Expected finite before_predict lag7. {where}"
    )
