# SPDX-License-Identifier: SUL-1.0
"""Exercise native Polars in-sample diagnostics on the target scale."""

import numpy as np
import pytest
from sklearn import dummy

from falak_ml import forecast

pl = pytest.importorskip("polars")


def _history():
    ds = np.r_[0:20, 5:20]
    return pl.DataFrame(
        {
            "unique_id": ["a"] * 20 + ["b"] * 15,
            "ds": ds,
            "y": ds**2 + 1,
            "weight": ds + 1,
        }
    )


@pytest.mark.parametrize("strategy", ["recursive", "stacked", "direct"])
def test_target_alignment_and_weights(strategy):
    """Check the exact training rows of each estimator on a ragged panel."""
    history = _history()
    fitted = forecast.fit_polars(
        history.lazy(),
        {"mean": dummy.DummyRegressor()},
        horizon=[1, 3],
        freq=1,
        strategy=strategy,
        lags=[1],
        sample_weight="weight",
        fitted=True,
    )
    rows = fitted.fitted_values()
    expected = [1] if strategy == "recursive" else [1, 3]
    assert rows["horizon"].unique().sort().to_list() == expected
    assert rows.height == sum(35 - 2 * lead for lead in expected)
    np.testing.assert_array_equal(
        rows["ds"], rows["origin"] + rows["horizon"] - 1
    )
    np.testing.assert_allclose(rows["actual"], rows["ds"] ** 2 + 1)
    for lead in expected:
        group = rows.filter(pl.col("horizon") == lead)
        train = rows if strategy == "stacked" else group
        mean = np.average(train["actual"], weights=train["ds"] + 1)
        np.testing.assert_allclose(group["prediction"], mean)


@pytest.mark.parametrize("strategy", ["recursive", "stacked", "direct"])
def test_nested_differences_scale_log_and_sparse_leads(strategy):
    """Each transformed series has a constant second difference."""
    history = _history().with_columns(
        y=(
            pl.col("y")
            * pl.when(pl.col("unique_id") == "a").then(0.002).otherwise(0.003)
        ).exp()
        - 1
    )
    rows = forecast.fit_polars(
        history,
        horizon=[1, 4, 6],
        strategy=strategy,
        freq=1,
        max_history=14,
        fitted=True,
        lags=[1],
        log1p=True,
        differences=[1, 3],
        scale="minmax",
    ).fitted_values()
    leads = [1] if strategy == "recursive" else [1, 4, 6]
    assert rows["horizon"].unique().sort().to_list() == leads
    assert rows["origin"].min() == 11
    np.testing.assert_allclose(rows["prediction"], rows["actual"], atol=1e-12)


def test_future_anchors_are_never_used():
    """A constant zero change forecasts the last released observation."""
    history = (
        _history()
        .filter(pl.col("unique_id") == "a")
        .with_columns(
            available_at=pl.when(pl.col("ds") == 8)
            .then(11)
            .otherwise(pl.col("ds"))
        )
    )
    rows = forecast.fit_polars(
        history,
        {"constant": dummy.DummyRegressor(strategy="constant", constant=0)},
        freq=1,
        horizon=4,
        lags=[4],
        differences=1,
        fitted=True,
    ).fitted_values()
    assert 9 not in rows["origin"]
    assert rows.filter(pl.col("origin") == 10).height == 4
    np.testing.assert_allclose(
        rows["prediction"], (rows["origin"] - 1) ** 2 + 1
    )


def test_unissued_covariate_truncates_differenced_path():
    """A missing middle training row cannot be filled with the actual."""
    history = _history().with_columns(
        promo=pl.col("ds"),
        known_at=pl.when(pl.col("ds") == 12).then(11).otherwise(-1),
    )
    rows = forecast.fit_polars(
        history,
        known=["promo"],
        horizon=3,
        freq=1,
        lags=[1],
        differences=1,
        fitted=True,
    ).fitted_values()
    assert rows.filter(pl.col("origin") == 11)["horizon"].to_list() == [1, 1]
    assert rows.filter(pl.col("origin") == 12).height == 6


def test_only_final_fit_retains_rows():
    """Rolling evaluation is unchanged by retaining training diagnostics."""
    options = dict(horizon=3, freq=1, windows=3, lags=[1])
    run = forecast.polars_run(_history(), fitted=True, **options)
    baseline = forecast.polars_run(_history(), **options)
    assert run.backtest.equals(baseline.backtest)
    assert run.future.equals(baseline.future)
    with pytest.raises(ValueError, match="fitted=True"):
        baseline.fitted.fitted_values()
    rows = run.fitted.fitted_values()
    assert rows["ds"].max() == 19
    rows.drop_in_place("prediction")
    assert "prediction" in run.fitted.fitted_values()
    with pytest.raises(ValueError, match="fitted"):
        forecast.fit_polars(_history(), horizon=1, freq=1, fitted=1)


def test_subset_updates_transfer_and_archives(tmp_path):
    """Only the original training population has fitted predictions."""
    fit = forecast.fit_polars(_history(), freq=1, horizon=2, fitted=True)
    rows = fit.fitted_values()
    subset = fit.subset(["b"])
    expected = rows.filter(pl.col("unique_id") == "b")
    assert subset.fitted_values().equals(expected)
    subset.update(pl.DataFrame({"unique_id": ["b"], "ds": [20], "y": [1]}))
    assert subset.fitted_values().equals(expected)
    transferred = fit.transfer(
        _history().with_columns(unique_id=pl.col("unique_id") + "2")
    )
    with pytest.raises(ValueError, match="fitted=True"):
        transferred.fitted_values()
    path = tmp_path / "fitted.falak"
    fit.save(path)
    restored = forecast.PolarsFitted.load(path)
    assert fit.predict().equals(restored.predict())
    with pytest.raises(ValueError, match="fitted=True"):
        restored.fitted_values()
