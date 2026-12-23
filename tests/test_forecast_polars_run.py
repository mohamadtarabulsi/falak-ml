# SPDX-License-Identifier: SUL-1.0
"""Validate direct Polars regressions and strict historical availability."""

import datetime

import numpy as np
import pytest
from sklearn import dummy, linear_model

from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _day(index):
    """Represent zero-based days as midnight timestamps."""
    return datetime.datetime(2025, 1, 1) + datetime.timedelta(days=index)


def _series(size=14, uid="002"):
    """Construct irregular target values and early known covariates."""
    return pl.DataFrame(
        {
            "unique_id": [uid] * size,
            "ds": [_day(i) for i in range(size)],
            "y": [(i * 5) % 11 for i in range(size)],
            "promotion": [i % 3 for i in range(size)],
            "known_at": [_day(i - 4) for i in range(size)],
        }
    )


@pytest.mark.parametrize("kind", ["csv", "parquet", "lazy", "frame"])
def test_no_conversion(tmp_path, monkeypatch, kind):
    """Fit with only Polars data and preserve zeros in CSV keys."""
    data = pl.concat([_series(), _series(uid="2")]).reverse()
    source = data
    if kind == "lazy":
        source = data.lazy()
    elif kind in ("csv", "parquet"):
        source = tmp_path / ("panel." + kind)
        getattr(data, "write_" + kind)(source)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Unexpected pandas conversion")

    monkeypatch.setattr(pl.DataFrame, "to_pandas", forbidden)
    monkeypatch.setattr(pl.Series, "to_pandas", forbidden)
    models = {
        "ridge": linear_model.Ridge(),
        "average": dummy.DummyRegressor(),
    }
    run = polars_run(source, models, windows=2, horizon=2, step=1)
    assert run.future.equals(run.fitted.predict())
    assert run.future["unique_id"].unique().sort().to_list() == ["002", "2"]
    assert run.leaderboard["n"].to_list() == [8, 8]
    assert run.backtest["origin"].unique().sort().to_list() == [
        _day(11),
        _day(12),
    ]
    assert run.future.height == 8
    assert not hasattr(models["ridge"], "coef_")
    for row in run.leaderboard.iter_rows(named=True):
        group = run.backtest.filter(pl.col("model") == row["model"])
        target = group["y"].to_numpy()
        error = group["prediction"].to_numpy() - target
        assert row["mae"] == pytest.approx(np.abs(error).mean())
        assert row["rmse"] == pytest.approx(np.mean(error**2) ** 0.5)
        assert row["wape"] == pytest.approx(
            np.abs(error).sum() / np.abs(target).sum()
        )


def test_reference_direct_fit():
    """Compare each lead to a manually assembled direct ridge regression."""
    values = _series()["y"].to_numpy().astype(float)
    fitted = fit_polars(
        _series(),
        horizon=3,
        lags=(1, 2),
        rolling=(3,),
        seasonal=((2, 2),),
        statistics=("mean",),
        quantiles=(0.25,),
    )

    def features(i):
        window = values[i - 3 : i]
        season = values[[i - 2, i - 4]]
        return [
            values[i - 1],
            values[i - 2],
            window.mean(),
            np.quantile(window, 0.25),
            season.mean(),
            np.quantile(season, 0.25),
        ]

    expected = []
    for lead in (1, 2, 3):
        model = linear_model.Ridge().fit(
            [features(i) for i in range(4, 15 - lead)], values[3 + lead :]
        )
        expected.append(model.predict([features(14)])[0])
    np.testing.assert_allclose(fitted.predict()["prediction"], expected)


def test_fitted_plans():
    """Aligned scenarios reuse the fitted estimators and ignore target data."""
    history = _series()
    plan = _series(16).tail(2).reverse()
    fitted = fit_polars(history, horizon=2, known=("promotion",))
    expected = fitted.predict(plan)
    complete = pl.concat([history, plan.with_columns(y=pl.lit(None, pl.Int64))])
    run = polars_run(complete, horizon=2, windows=2, known=("promotion",))
    assert run.future.equals(expected)
    assert fitted.predict(plan.drop("y")).equals(expected)
    changed = plan.with_columns(promotion=pl.col("promotion") + 10)
    assert not fitted.predict(changed).equals(expected)
    with pytest.raises(ValueError, match="known_at"):
        fitted.predict(plan.with_columns(known_at=pl.lit(_day(14))))
    for invalid, message in (
        (None, "append these rows to the data with an empty y"),
        (plan.head(1), "No row for 002 on 2025-01-15"),
        (pl.concat([plan, plan]), "More than one row for 002 on 2025-01-15"),
    ):
        with pytest.raises(ValueError, match=message):
            fitted.predict(invalid)


def test_late_training_labels_and_lag_inputs():
    """A delayed y cannot appear in lags at or before its release time."""
    series = _series()
    data = series.with_columns(
        available_at=pl.when(pl.col("ds") == _day(3))
        .then(pl.lit(_day(5)))
        .otherwise(pl.col("ds"))
    )
    fitted = fit_polars(data, horizon=2, lags=(1, 2))
    values = series["y"].to_numpy()
    # The value at index 3 is released by final fit. It can be a label,
    # but simulated issues 4 and 5 cannot use it in their input features.
    indices = np.array([2, 3, 6, 7, 8, 9, 10, 11, 12])
    model = linear_model.Ridge().fit(
        np.column_stack([values[indices - 1], values[indices - 2]]),
        values[indices + 1],
    )
    np.testing.assert_allclose(fitted.estimators["ridge"][2].coef_, model.coef_)


def test_known_at_historical_lead():
    """Covariates arriving at a simulated origin cannot train that lead."""
    data = _series().with_columns(
        known_at=pl.when(pl.col("ds") == _day(4))
        .then(pl.lit(_day(3)))
        .otherwise(pl.col("known_at"))
    )
    changed = data.with_columns(
        promotion=pl.when(pl.col("ds") == _day(4))
        .then(1000)
        .otherwise(pl.col("promotion"))
    )
    results = [
        fit_polars(table, horizon=2, lags=(1,), known=("promotion",))
        .predict(_series(16).tail(2))["prediction"]
        .to_list()
        for table in (data, changed)
    ]
    assert results[0][0] != results[1][0]
    assert results[0][1] == results[1][1]


def test_late_eval_label():
    """Mask unreleased evaluation data and wait on lagged inputs."""
    data = _series().with_columns(
        available_at=pl.when(pl.col("ds") >= _day(12))
        .then(pl.lit(_day(14)))
        .otherwise(pl.col("ds"))
    )
    changed = data.with_columns(
        y=pl.when(pl.col("ds") >= _day(12)).then(12345).otherwise(pl.col("y"))
    )
    first, second = [
        polars_run(frame, horizon=2, windows=1, lags=(3,))
        for frame in (data, changed)
    ]
    assert first.backtest.equals(second.backtest)
    assert first.future.equals(second.future)
    assert first.backtest["y"].null_count() == 2
    assert first.leaderboard.row(0) == ("ridge", 0, None, None, None)
    with pytest.raises(ValueError, match="Unreleased"):
        fit_polars(data, horizon=1)
    with pytest.raises(ValueError, match="Unreleased"):
        fit_polars(data, horizon=1, lags=(), rolling=(3,))


def test_zero_wape_and_ns():
    """Retain one-nanosecond release and origin boundaries."""
    stamps = [f"2025-01-01T02:00:00.{i:09d}+02:00" for i in range(10)]
    data = pl.DataFrame({"ds": stamps, "y": [0] * 10})
    run = polars_run(data, horizon=1, windows=1, freq="ns")
    assert run.leaderboard.row(0) == ("ridge", 1, 0.0, 0.0, None)
    assert run.future["origin"].cast(pl.Int64)[0] % 1_000 == 10
    late = data.with_columns(
        available_at=pl.lit("2025-01-01T00:00:00.000000010Z")
    )
    with pytest.raises(ValueError, match="Unreleased"):
        fit_polars(late, horizon=1, freq="ns")


def test_end_of_ns_range():
    """Accept the last representable timestamp and reject wraparound."""
    stride = 86_400_000_000_000
    dates = [2**63 - 1 - stride * i for i in range(14, 0, -1)]
    series = _series().with_columns(ds=pl.Series(dates).cast(pl.Datetime("ns")))
    result = fit_polars(series, horizon=1).predict()
    assert result["ds"].cast(pl.Int64)[0] == 2**63 - 1
    with pytest.raises(ValueError, match="outside nanosecond"):
        fit_polars(series, horizon=2)


def test_calendar_and_label_requirements():
    """Reject gaps, duplicates, invalid times and premature releases."""
    data = _series()
    gap = data.filter(pl.col("ds") != _day(6))
    with pytest.raises(ValueError, match="regular calendar"):
        fit_polars(gap, horizon=1)
    for bad in (pl.concat([data, data]), pl.concat([_series(uid="3"), gap])):
        with pytest.raises(ValueError, match="row per series"):
            fit_polars(bad, horizon=1)
    with pytest.raises(ValueError, match="complete history"):
        fit_polars(
            data.with_columns(y=pl.when(pl.col("ds") != _day(7)).then("y")),
            horizon=1,
        )
    with pytest.raises(ValueError, match="on or after"):
        fit_polars(data.with_columns(available_at="known_at"), horizon=1)
    for stamp in (
        "2525-01-01",
        "2025-02-30",
        "2025-01-02T12:00:00.1000000001",
        "1677-09-21T01:12:43.145224192+01:00",
        "2262-04-11T23:47:16.854775808",
    ):
        with pytest.raises(ValueError, match="ISO"):
            fit_polars(data.with_columns(ds=pl.lit(stamp)), horizon=1)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (True, "numeric"),
        (float("nan"), "finite"),
        ("inf", "finite"),
        ("1e-500", "precision"),
        ("010100000000000001", "precision"),
        (2**53 + 1, "precision"),
    ],
)
def test_invalid_numbers(value, message):
    """Never silently train on underflowed or rounded integers."""
    data = _series().with_columns(y=pl.lit(value))
    with pytest.raises(ValueError, match=message):
        fit_polars(data, horizon=1)


def test_decimal_columns():
    """Decimals from a database train like the same numbers in a file."""
    data = _series().with_columns(
        (pl.col("y", "promotion") / 8 + 0.1).round(3).cast(pl.Decimal(12, 3))
    )
    options = {"horizon": 2, "past": ("promotion",)}
    text = data.with_columns(pl.col("y", "promotion").cast(pl.String))
    floats = data.with_columns(pl.col("y", "promotion").cast(pl.Float64))
    result = fit_polars(data, **options).predict()
    assert result.equals(fit_polars(text, **options).predict())
    np.testing.assert_allclose(
        result["prediction"],
        fit_polars(floats, **options).predict()["prediction"],
    )
    large = pl.Series([2**53 + 1], dtype=pl.Decimal(38, 0))
    with pytest.raises(ValueError, match="precision"):
        fit_polars(data.with_columns(y=large.first()), horizon=1)


def test_bad_options_and_coverage():
    """Require complete plans, estimable leads and valid configurations."""
    data = _series()
    for known in (("lag1",), ("*", "promotion"), ("ds",), ("x", "x"), "day"):
        with pytest.raises(ValueError, match="known"):
            fit_polars(data, horizon=1, known=known)
    with pytest.raises(ValueError, match="Missing columns"):
        fit_polars(data.drop("promotion"), horizon=2, known=("promotion",))
    with pytest.raises(ValueError, match="append these rows"):
        polars_run(data, horizon=1, windows=1, known=("promotion",))
    with pytest.raises(ValueError, match="requires selected"):
        fit_polars(data, horizon=1).predict(data)
    with pytest.raises(ValueError, match="Too few"):
        polars_run(data, horizon=2, windows=7)
    with pytest.raises(ValueError, match="No released training"):
        fit_polars(data, horizon=8)
    with pytest.raises(ValueError, match="models"):
        fit_polars(data, {}, horizon=2)
    with pytest.raises(ValueError, match="supported freq"):
        fit_polars(data, horizon=2, freq="X")


@pytest.mark.parametrize(
    "models", [[linear_model.Ridge()], linear_model.Ridge(), {}]
)
def test_models_need_names(models):
    """Show how to name a model that comes alone or in a list."""
    with pytest.raises(ValueError, match=r"example \{'ridge': Ridge\(\)\}"):
        fit_polars(_series(), models, horizon=1)
