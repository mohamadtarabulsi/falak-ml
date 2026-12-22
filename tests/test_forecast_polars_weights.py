# SPDX-License-Identifier: SUL-1.0
"""Validate target-aligned sample weights in native Polars forecasts."""

import numpy as np
import pytest
from sklearn import dummy, linear_model, neighbors, pipeline, preprocessing

from falak_ml.forecast import (
    PolarsFitted,
    fit_polars,
    polars_cv,
    polars_run,
)

pl = pytest.importorskip("polars")


def _history(size=14):
    """Use a nonlinear target to distinguish shifts in relative weight."""
    step = np.arange(size)
    return pl.DataFrame({"ds": step, "y": step**2, "w": step})


def _options(**overrides):
    return {
        "freq": 1,
        "lags": [1],
        "sample_weight": "w",
        "models": {"mean": dummy.DummyRegressor()},
        **overrides,
    }


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_sparse_weights(strategy):
    """All strategies use the target date's weight at each refit."""
    run = polars_run(
        _history().reverse().lazy(),
        horizon=[1, 3],
        windows=3,
        step=1,
        strategy=strategy,
        refit=2,
        **_options(),
    )
    for frame in (run.backtest, run.future):
        for row in frame.iter_rows(named=True):
            origin = row["origin"]
            stop = 9 if origin == 10 else origin
            leads = {
                "direct": [row["horizon"]],
                "stacked": [1, 3],
                "recursive": [1],
            }[strategy]
            targets = np.concatenate([np.arange(k, stop) for k in leads])
            expected = np.average(targets**2, weights=targets)
            assert row["prediction"] == pytest.approx(expected)


def test_released_weights():
    """A label released exactly at the cutoff must wait until the next fit."""
    data = _history(13).with_columns(
        available_at=pl.when(pl.col("ds") == 3).then(10).otherwise("ds"),
        w=pl.when((pl.col("ds") != 3) & (pl.col("ds") < 10)).then("w"),
    )
    options = _options(horizon=1, gap=1, windows=2, step=1)
    result = polars_cv(data.head(12), **options)
    assert result["origin"].to_list() == [9, 10]
    for row in result.iter_rows(named=True):
        # Target 3 is unpublished and target 5 would use 3 as an input.
        idx = np.setdiff1d(np.arange(2, row["origin"]), [3, 5])
        assert row["prediction"] == pytest.approx(
            np.average(idx**2, weights=idx)
        )
    with pytest.raises(ValueError, match="complete"):
        polars_cv(
            data.with_columns(
                w=pl.when(pl.col("ds") == 3).then(None).otherwise("ds")
            ),
            **options,
        )


@pytest.mark.parametrize("extension", ["csv", "parquet"])
def test_unbalanced_panel(tmp_path, extension):
    """Weights stay keyed by series and date through loading and sorting."""
    first = _history().with_columns(unique_id=pl.lit("first"))
    second = (
        _history()
        .slice(4)
        .with_columns(
            unique_id=pl.lit("second"), y=pl.col("y") + 100, w=pl.col("w") * 3
        )
    )
    data = pl.concat([second, first]).sort("ds", descending=True)
    path = tmp_path / f"panel.{extension}"
    if extension == "parquet":
        data.write_parquet(path)
    else:
        data.write_csv(path)
    fitted = fit_polars(path, horizon=[2], **_options())
    targets = pl.concat([first.slice(2), second.slice(2)])
    expected = np.average(targets["y"], weights=targets["w"])
    np.testing.assert_allclose(fitted.predict()["prediction"], expected)


def test_transform_and_history_window():
    """Difference, scale and truncate before aligning training examples."""
    fitted = fit_polars(
        _history(),
        horizon=1,
        differences=1,
        scale=True,
        max_history=8,
        **_options(),
    )
    targets = np.arange(8, 14)
    expected = 13**2 + np.average(2 * targets - 1, weights=targets)
    assert fitted.predict()["prediction"][0] == pytest.approx(expected)


def test_pipeline_roundtrip(tmp_path):
    """Reuse the weighted scaler and ridge fit without supplying weights."""
    model = pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.Ridge()
    )
    history = _history()
    fitted = fit_polars(
        history,
        horizon=1,
        **_options(models={"ridge": model}),
    )
    weights = history["w"].to_numpy()[1:]
    target = history["y"].to_numpy()
    model.fit(
        target[:-1, None],
        target[1:],
        standardscaler__sample_weight=weights,
        ridge__sample_weight=weights,
    )
    assert "w" not in fitted.feature_names
    assert "w" not in fitted.checkpoint().columns
    path = tmp_path / "weighted.falak"
    fitted.save(path)
    restored = PolarsFitted.load(path)
    for fit in (fitted, restored):
        np.testing.assert_allclose(
            fit.predict()["prediction"], model.predict([[13**2]])
        )
    extra = _history(16).tail(2)
    restored.update(extra.drop("w"))
    fitted.update(extra.with_columns(w=pl.lit(-1)))
    restored.save(path)
    for fit in (restored, fitted, PolarsFitted.load(path)):
        np.testing.assert_allclose(
            fit.predict()["prediction"], model.predict([[15**2]])
        )


def test_yes_or_no_weights():
    """True keeps a row in training and False leaves it out."""
    data = _history().with_columns(w=pl.col("ds") % 3 == 0)
    found = [
        fit_polars(rows, horizon=1, **_options()).predict()
        for rows in (data, data.cast({"w": pl.Int64}))
    ]
    assert found[0].equals(found[1])
    assert found[0]["prediction"].item() == np.mean([9, 36, 81, 144])


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), "x"])
def test_invalid_training_weights(value):
    """Invalid training inputs fail before fitting any estimator."""
    with pytest.raises(ValueError, match="finite numeric|nonnegative"):
        fit_polars(
            _history().with_columns(w=pl.lit(value)), horizon=1, **_options()
        )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_no_weight_for_later_lead(strategy):
    """Each trained lead needs some strictly positive weight."""
    data = _history().with_columns(w=(pl.col("ds") < 3).cast(pl.Int32))
    with pytest.raises(ValueError, match="positive sample_weight for lead 3"):
        fit_polars(data, strategy=strategy, horizon=[1, 3], **_options())


@pytest.mark.parametrize("weight", ["y", "w", "lag1", "*", 2, ""])
def test_conflicting_weights(weight):
    """Check reserved names, invalid types and overlaps with regressors."""
    with pytest.raises(ValueError, match="weight column"):
        fit_polars(
            _history(),
            horizon=1,
            past=["w"],
            **_options(sample_weight=weight),
        )


def test_missing_weights():
    """Flag a training column that is entirely absent."""
    with pytest.raises(ValueError, match="Missing columns.*w"):
        fit_polars(_history().drop("w"), horizon=1, **_options())


def test_unsupported_estimator():
    """A regressor cannot silently discard requested weights."""
    with pytest.raises(ValueError, match="must accept sample_weight"):
        fit_polars(
            _history(),
            horizon=1,
            **_options(models={"knn": neighbors.KNeighborsRegressor()}),
        )


def test_future_features_need_no_weights():
    """When a promo was published too late its training row is excluded."""
    data = _history(16).with_columns(
        promo=pl.col("ds") % 2,
        known_at=pl.when(pl.col("ds") == 8).then(7).otherwise(pl.col("ds") - 3),
        y=pl.when(pl.col("ds") < 14).then("y"),
        w=pl.when((pl.col("ds") < 14) & (pl.col("ds") != 8)).then("w"),
    )
    fitted = fit_polars(data, known=["promo"], horizon=[2], **_options())
    future = data.tail(1).select("ds", "promo", "known_at")
    idx = np.setdiff1d(np.arange(2, 14), [8])
    expected = np.average(idx**2, weights=idx)
    np.testing.assert_allclose(fitted.predict(future)["prediction"], expected)


def test_weights_overflow():
    """Reject an infinite total even when all weights are finite."""
    data = _history().with_columns(w=pl.lit(1.0e308))
    with pytest.raises(ValueError, match="exceeds numeric range"):
        fit_polars(data, horizon=1, **_options())
