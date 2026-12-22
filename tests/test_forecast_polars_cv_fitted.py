# SPDX-License-Identifier: SUL-1.0
"""Check alignment and separation of in-sample and held-out Polars rows."""

import numpy as np
import pytest
from sklearn import dummy

from falak_ml import forecast

pl = pytest.importorskip("polars")


def _panel():
    steps = np.r_[0:24, 4:24]
    return pl.DataFrame(
        {
            "unique_id": ["s"] * 24 + ["t"] * 20,
            "ds": steps,
            "y": steps**2 + 1,
            "available_at": steps + 2,
            "volume": steps + 1,
        }
    )


@pytest.mark.parametrize(
    "refit, folds", [(True, [15, 18, 21]), (False, [15]), (2, [15, 21])]
)
def test_diagnostics_once_per_fit(refit, folds):
    """The same weights and release cutoffs govern fitted and held-out rows."""
    kwargs = dict(
        models={"mean": dummy.DummyRegressor()},
        horizon=2,
        gap=1,
        windows=3,
        step=3,
        freq=1,
        refit=refit,
        lags=[4],
        sample_weight="volume",
    )
    result = forecast.polars_cv(_panel().lazy(), fitted=True, **kwargs)
    assert result.predictions.equals(forecast.polars_cv(_panel(), **kwargs))
    rows = result.fitted
    assert rows["fold_origin"].unique().sort().to_list() == folds
    assert rows["horizon"].unique().sort().to_list() == [2, 3]
    for fold in folds:
        train = rows.filter(pl.col("fold_origin") == fold)
        assert train["ds"].max() == fold - 3
        for lead in [2, 3]:
            group = train.filter(pl.col("horizon") == lead)
            assert group["ds"].min() == 4 + lead - 1
            mean = np.average(group["actual"], weights=group["ds"] + 1)
            np.testing.assert_allclose(group["prediction"], mean)
            held = result.predictions.filter(
                (pl.col("origin") == fold) & (pl.col("horizon") == lead)
            )
            np.testing.assert_allclose(held["prediction"], mean)


@pytest.mark.parametrize("strategy", ["recursive", "stacked", "direct"])
def test_timestamps_transforms_and_callback_boundary(strategy):
    """Callbacks see forecast rows only, including for nested transforms."""
    panel = (
        _panel()
        .drop("available_at")
        .with_columns(
            ds=pl.datetime(2024, 1, 1) + pl.duration(days=pl.col("ds"))
        )
    )
    result = forecast.polars_cv(
        panel,
        horizon=[1, 3],
        windows=2,
        strategy=strategy,
        differences=[1, 1],
        lags=[1],
        scale="standard",
        level=0.6,
        fitted=True,
        after_predict=lambda rows: rows.with_columns(prediction=pl.lit(0.0)),
    )
    assert result.predictions["prediction"].sum() == 0
    assert "lower" in result.predictions.columns
    train = result.fitted
    assert train["fold_origin"].dtype == train["ds"].dtype
    assert (train["ds"] < train["fold_origin"]).all()
    assert train["horizon"].max() == (1 if strategy == "recursive" else 3)
    np.testing.assert_allclose(train["prediction"], train["actual"])


def test_reject_invalid_flag():
    with pytest.raises(ValueError, match="fitted"):
        forecast.polars_cv(_panel(), horizon=2, windows=1, freq=1, fitted=1)


@pytest.mark.parametrize("categorical", [False, True])
def test_fitted_bands_by_origin(categorical, monkeypatch):
    """A later refit must never contribute residuals to earlier bands."""
    panel = _panel()
    options = {}
    evaluate = forecast.polars_cv
    if categorical:
        panel = panel.with_columns(district=pl.col("unique_id"))
        options = dict(categorical=["district"], static=["district"])
        evaluate = forecast.categorical_polars_cv
    result = evaluate(
        panel,
        models={
            "mean": dummy.DummyRegressor(),
            "med": dummy.DummyRegressor(strategy="median"),
        },
        horizon=[1, 3],
        windows=3,
        step=3,
        freq=1,
        refit=2,
        lags=[4],
        fitted=True,
        levels=[0.8, 0.9],
        **options,
    )

    def reject(*_args, **_kwargs):
        pytest.fail("Training diagnostics must reuse retained values")

    monkeypatch.setattr(dummy.DummyRegressor, "fit", reject)
    monkeypatch.setattr(dummy.DummyRegressor, "predict", reject)
    assert result.fitted_values().equals(result.fitted)
    assert result.fitted_values(horizon=2)["horizon"].unique().to_list() == [1]
    bands = result.fitted_values(levels=[0.75, 0.5])
    assert bands.height == 2 * result.fitted.height
    assert bands["level"].to_list() == [0.75, 0.5] * result.fitted.height
    single = result.fitted_values(horizon=[3], levels=[0.5])
    assert single.equals(
        bands.filter((pl.col("level") == 0.5) & (pl.col("horizon") == 3))
    )
    groups = ["fold_origin", "unique_id", "model", "horizon"]
    selected = bands.filter(pl.col("level") == 0.5)
    assert selected.select(groups).unique().height == 16
    for group in selected.partition_by(groups):
        errors = group["actual"].to_numpy() - group["prediction"].to_numpy()
        expected = np.std(errors, ddof=1)
        assert group["n_residuals"].unique().to_list() == [group.height]
        np.testing.assert_allclose(group["residual_scale"], expected)
        np.testing.assert_allclose(
            group["prediction"] - group["lower"], 0.6744897501960817 * expected
        )
    assert result.predictions["level"].unique().sort().to_list() == [0.8, 0.9]


def test_fitted_band_validation():
    """A validation gap can leave the first lead out of training."""
    result = forecast.polars_cv(
        _panel(),
        freq=1,
        horizon=[1, 3],
        gap=1,
        windows=2,
        fitted=True,
        lags=[4],
    )
    with pytest.raises(ValueError, match="No fitted"):
        result.fitted_values(horizon=1)
    with pytest.raises(ValueError, match="exceeds"):
        result.fitted_values(horizon=5)
    with pytest.raises(ValueError, match="only fitted"):
        result.fitted_values(horizon=[3])
    with pytest.raises(ValueError, match="level"):
        result.fitted_values(levels=[0.5, 0.5])
