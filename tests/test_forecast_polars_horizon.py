# SPDX-License-Identifier: SUL-1.0
"""Checks prediction lead changes against fully fitted reference models."""

import numpy as np
import pytest

from falak_ml import forecast

pl = pytest.importorskip("polars")


def _data(size=40):
    return pl.DataFrame(
        {
            "ds": range(size),
            "y": np.arange(size) ** 2 + np.arange(size) % 7,
            "promo": np.arange(size) % 5,
            "known_at": np.arange(size) - 10,
        }
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_restrict_cached_plan(strategy):
    """Subselect stored features without replacing the original plan."""
    future = _data(45).tail(5).with_columns(y=pl.lit(None, pl.Int64))
    options = {}
    if strategy != "recursive":
        options["known_by_horizon"] = {2: []}
    fit = forecast.fit_polars(
        _data().vstack(future),
        horizon=[2, 5],
        freq=1,
        known=["promo"],
        strategy=strategy,
        **options,
    )
    original = fit.predict()
    assert fit.predict(horizon=[2]).equals(original.head(1))
    assert fit.predict(horizon=[5]).equals(original.tail(1))
    assert fit.predict().equals(original)
    if strategy == "recursive":
        assert fit.predict(horizon=3)["horizon"].to_list() == [1, 2, 3]
        assert fit.make_future_dataframe(horizon=[2]).height == 2
    else:
        assert fit.predict(horizon=3).equals(original.head(1))
        assert fit.make_future_dataframe(horizon=[2]).height == 1
        with pytest.raises(ValueError, match="fitted leads"):
            fit.predict(horizon=1)
        with pytest.raises(ValueError, match="fitted leads"):
            fit.predict(horizon=[1, 2])
        with pytest.raises(ValueError, match="exceeds"):
            fit.predict(horizon=6)


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_intermediate_steps(strategy, tmp_path):
    """Inversion and user hooks consume every necessary intermediate step."""
    options = dict(strategy=strategy, differences=(1, 7), freq=1, scale=True)
    dense = forecast.fit_polars(_data(), horizon=7, **options)
    fit = forecast.fit_polars(
        _data(), horizon=2 if strategy == "recursive" else 7, **options
    )
    expected = dense.predict().filter(pl.col("horizon").is_in([2, 6]))
    observed = []

    def remember(frame):
        observed.extend(frame["horizon"])
        return frame

    leads = [2, 6]
    assert fit.make_future_dataframe(horizon=leads)["ds"].to_list() == list(
        range(40, 46)
    )
    assert fit.predict(horizon=leads, after_predict=remember).equals(expected)
    assert observed == list(range(1, 7))
    path = tmp_path / "fitted.falak"
    fit.save(path)
    loaded = forecast.load_polars(path)
    assert loaded.predict(horizon=leads).equals(expected)
    assert loaded.predict().equals(fit.predict())


def test_extension_with_known_features():
    """Recheck keys and publication times at the original issue date."""
    opts = dict(strategy="recursive", freq=1, known=["promo"])
    future = _data(45).tail(5)
    reference = forecast.fit_polars(_data(), horizon=5, **opts).predict(future)
    fit = forecast.fit_polars(
        _data().vstack(future.head(2).with_columns(y=pl.lit(None, pl.Int64))),
        horizon=2,
        **opts,
    )
    leads = [5]
    grid = fit.make_future_dataframe(horizon=leads)
    assert grid["ds"].equals(future["ds"])
    assert fit.get_missing_future(future.tail(1), horizon=leads).equals(
        grid.head(4)
    )
    assert fit.predict(future.reverse(), horizon=leads).equals(
        reference.tail(1)
    )
    with pytest.raises(ValueError, match="columns unique_id, ds, promo"):
        fit.predict(horizon=leads)
    with pytest.raises(ValueError, match="No row for series on"):
        fit.predict(future.tail(1), horizon=leads)
    with pytest.raises(ValueError, match="strictly before"):
        fit.predict(
            future.with_columns(
                known_at=pl.when(pl.col("ds") == 42)
                .then(40)
                .otherwise("known_at")
            ),
            horizon=leads,
        )
    assert fit.predict().equals(reference.head(2))


def test_partial_panel_future():
    """Forecast chosen series at different origins with a shared lead set."""

    def series(key):
        return _data(41).with_columns(unique_id=pl.lit(key))

    fit = forecast.fit_polars(
        pl.concat([series(key).head(40) for key in "cba"]),
        horizon=1,
        freq=1,
        strategy="recursive",
        known=["promo"],
    )
    stream = forecast.incremental_polars(fit)
    stream.update(series("b").tail(1))
    opts = dict(ids=["a", "b"], horizon=[3, 4])
    grid = stream.make_future_dataframe(**opts)
    assert grid.rows() == [
        (key, day)
        for key, start in zip("ab", [40, 41])
        for day in range(start, start + 4)
    ]
    assert stream.get_missing_future(grid.tail(6), **opts).equals(grid.head(2))
    plan = grid.with_columns(known_at=39, promo=1)
    actual = stream.predict(plan, **opts)
    assert actual.select("unique_id", "origin", "ds").rows() == [
        ("a", 40, 42),
        ("a", 40, 43),
        ("b", 41, 43),
        ("b", 41, 44),
    ]


def test_calendar_precision():
    """Do not round origins to microsecond precision during extension."""
    start = 1_700_000_000_000_000_003
    dates = _data().with_columns(
        ds=(pl.col("ds") * 11 + start).cast(pl.Datetime("ns"))
    )
    opts = dict(freq="11ns", strategy="recursive", date_features=["weekday"])
    model = forecast.fit_polars(dates, horizon=1, **opts)
    reference = forecast.fit_polars(dates, horizon=4, **opts)
    prediction = model.predict(horizon=4)
    assert prediction.equals(reference.predict())
    assert prediction["ds"].cast(pl.Int64).to_list() == [
        start + i * 11 for i in range(40, 44)
    ]


def test_overflow():
    """Reject overflows before extending beyond the end of the calendar."""
    data = _data().with_columns(ds=pl.col("ds") + (2**63 - 41))
    fit = forecast.fit_polars(data, horizon=1, freq=1, strategy="recursive")
    with pytest.raises(ValueError, match="outside integer range"):
        fit.predict(horizon=2)


@pytest.mark.parametrize("invalid", [0, True, "3", [1, 1], [], [2, 1], [3.1]])
def test_bad_leads(invalid):
    """Validate requested leads with the same rules used during fitting."""
    fit = forecast.fit_polars(_data(), horizon=5, freq=1)
    with pytest.raises(ValueError):
        fit.predict(horizon=invalid)
