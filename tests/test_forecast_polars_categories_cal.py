# SPDX-License-Identifier: SUL-1.0
"""Interval calibration on numeric targets with categorical predictors."""

import json

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import polars_archive

pl = pytest.importorskip("polars")


def _rows(start, end, keys="ab"):
    return pl.DataFrame(
        [
            {
                "unique_id": key,
                "ds": step,
                "known_at": -1,
                "offer": (
                    "new" if step >= 45 else "sale" if step % 2 else "full"
                ),
                "weather": step % 3,
                "store": "city" if key == "a" else "town",
                "y": step / 7 + (step % 2) * 5 - step % 3 + (key == "a"),
            }
            for key in keys
            for step in range(start, end)
        ]
    )


def _options():
    return {
        "freq": 1,
        "horizon": (1, 3),
        "known": ("offer",),
        "known_by_horizon": {3: ()},
        "past": ("weather",),
        "static": ("store",),
        "categorical": ("offer", "weather", "store"),
        "lags": (1, 2),
    }


def _plan(model):
    return model.make_future_dataframe().with_columns(
        offer=pl.lit("flash"), known_at=pl.lit(0)
    )


@pytest.mark.parametrize("refit", [False, True, 2])
def test_published_categories_and_residuals(refit):
    """Each calibration origin matches the categorical rolling evaluation."""
    data = _rows(0, 48)
    model = forecast.CategoricalPolars.calibrate(
        data.reverse().lazy(),
        windows=5,
        level=0.5,
        asymmetric=True,
        refit=refit,
        **_options(),
    )
    folds = forecast.categorical_polars_cv(
        data, windows=5, refit=refit, **_options()
    )
    expected = folds.sort("unique_id", "ds")
    errors = model.errors.sort("unique_id", "ds")
    np.testing.assert_allclose(
        errors["signed_error"], expected["y"] - expected["prediction"]
    )
    assert ("new" in model.categories["offer"]) == (refit is not False)
    baseline = forecast.fit_categorical_polars(
        _rows(0, 33) if refit is False else data, **_options()
    )
    if refit is False:
        baseline.update(_rows(33, 48))
    issued = model.predict(_plan(model))
    np.testing.assert_allclose(
        issued["prediction"], baseline.predict(_plan(model))["prediction"]
    )
    assert issued["n_calibration"].to_list() == [5] * 4
    assert issued["lower"].null_count() == issued["upper"].null_count() == 0


def test_partial_stream_roundtrip(tmp_path):
    """Staggered origins, sparse leads and per-call levels survive reload."""
    model = forecast.CategoricalPolars.calibrate(
        _rows(0, 48),
        windows=5,
        calibration_window=4,
        keep_last_n=10,
        **_options(),
    )
    before = model.errors
    assert model.update(_rows(48, 49, "a")) is model
    assert model.errors.equals(before)
    plan = _plan(model)
    assert model.get_missing_future(plan.head(3)).height == 1
    issued = model.predict(plan, levels=(0.5, 0.6))
    assert issued["n_calibration"].to_list() == [4] * 8
    path = tmp_path / "sales.falak"
    model.save(path)
    loaded = forecast.CategoricalPolars.load_calibrated(path)
    assert loaded.origins.equals(model.origins)
    assert loaded.categories == model.categories
    assert loaded.predict(plan, levels=(0.5, 0.6)).equals(issued)
    subset = plan.filter(unique_id="a", ds=49)
    result = loaded.predict(subset, ids=["a"], horizon=[1], level=0.5)
    assert result["ds"].to_list() == [49]


def test_recalibrate_and_transfer():
    """Later plans must be encoded with the original vocabulary."""
    source = forecast.CategoricalPolars.calibrate(
        _rows(0, 48), windows=4, asymmetric=True, **_options()
    )
    source_errors = source.errors
    data = _rows(48, 60).with_columns(offer=pl.lit("unseen"))
    refreshed = source.recalibrate(data)
    assert refreshed.categories == source.categories
    assert refreshed.errors["origin"].min() == 48
    manual = source.predict(
        data.join(source.make_future_dataframe(), on=["unique_id", "ds"])
    )
    for row in manual.iter_rows(named=True):
        key, stamp = row["unique_id"], row["ds"]
        actual = data.filter(unique_id=key, ds=stamp)["y"].item()
        error = refreshed.errors.filter(unique_id=key, ds=stamp)[
            "signed_error"
        ].item()
        assert error == pytest.approx(actual - row["prediction"])
    new = source.transfer(_rows(0, 60, "c"))
    assert new.errors["unique_id"].unique().to_list() == ["c"]
    assert new.predict(_plan(new))["n_calibration"].to_list() == [4, 4]
    assert source.errors.equals(source_errors)
    with pytest.raises(ValueError, match="Unseen static"):
        source.transfer(_rows(0, 60, "c").with_columns(store=pl.lit("farm")))


def test_late_releases_and_invalid_settings():
    """The final fit and residuals exclude labels published at issuance."""
    data = _rows(0, 48).with_columns(
        available_at=pl.col("ds") + 1,
        offer=pl.when(pl.col("ds") == 47)
        .then(pl.lit("late"))
        .otherwise(pl.col("offer")),
    )
    options = _options()
    options.update(lags=(2,), past=(), categorical=("offer", "store"))
    model = forecast.CategoricalPolars.calibrate(data, windows=4, **options)
    assert "late" not in model.categories["offer"]
    assert model.errors["ds"].max() == 45
    for args in (dict(step=2), dict(level=None), dict(level=1.5)):
        with pytest.raises(ValueError):
            forecast.CategoricalPolars.calibrate(
                data, windows=4, **args, **options
            )


def test_archive_validation(tmp_path):
    """Check vocabulary width and interval support against the numeric state."""
    path = tmp_path / "calibrated.falak"
    model = forecast.CategoricalPolars.calibrate(
        _rows(0, 48), windows=4, **_options()
    )
    model.save(path)
    block, payload = polars_archive.read(path)
    for target in ("categorical", "calibration"):
        data = polars_archive.decode(block)
        if target == "categorical":
            data[target]["levels"]["offer"].pop()
        else:
            data[target]["errors"]["absolute_error"][0] = -1
        polars_archive.write(path, json.dumps(data).encode(), payload)
        with pytest.raises(ValueError, match="archive"):
            forecast.CategoricalPolars.load_calibrated(path)
