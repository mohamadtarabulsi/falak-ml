# SPDX-License-Identifier: SUL-1.0
"""Check Box-Cox transforms, feedback, release timing and archives."""

import json

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml.forecast import polars_archive
from falak_ml.forecast.polars_cv import polars_cv
from falak_ml.forecast.polars_persistence import load_polars
from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _data(start=0, stop=14, factor=1, name="A"):
    return pl.DataFrame(
        {
            "unique_id": [name] * (stop - start),
            "ds": range(start, stop),
            "y": factor * np.arange(start + 1, stop + 1),
        }
    )


def _constant(value=0):
    return {"zero": DummyRegressor(strategy="constant", constant=value)}


def _mean(stop):
    return np.exp(np.log(np.arange(1, stop + 1)).mean())


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_inverse_by_series(strategy):
    """A transformed zero represents the series geometric mean."""
    panel = pl.concat([_data(2, factor=50, name="B"), _data()]).reverse()
    fitted = fit_polars(
        panel,
        _constant(),
        boxcox=True,
        horizon=3,
        freq=1,
        lags=(1,),
        fitted=True,
        strategy=strategy,
    )
    for rows in (fitted.fitted_values(), fitted.predict()):
        for series in rows.partition_by("unique_id"):
            values = panel.filter(pl.col("unique_id") == series["unique_id"][0])
            expected = np.exp(np.log(values["y"].to_numpy()).mean())
            np.testing.assert_allclose(series["prediction"], expected)


def test_feedback_after_inverse():
    """Edited original-unit outputs become the next differencing anchors."""
    fitted = fit_polars(
        _data(),
        _constant(),
        boxcox=True,
        horizon=3,
        freq=1,
        lags=(1,),
        fitted=True,
        strategy="recursive",
        differences=1,
    )
    observed = fitted.fitted_values()
    np.testing.assert_allclose(observed["prediction"], observed["actual"] - 1)
    np.testing.assert_allclose(fitted.predict()["prediction"], 14)
    result = fitted.predict(
        after_predict=lambda f: f.with_columns(
            prediction=pl.col("prediction") + 1
        )
    )
    np.testing.assert_allclose(result["prediction"], [15, 16, 17])
    with pytest.raises(ValueError, match="positive"):
        fitted.predict(after_predict=lambda f: f.with_columns(prediction=0))


def test_release_at_origin_waits():
    """Origin ten cannot see the value reported that same instant."""
    data = _data().with_columns(
        available_at=pl.when(pl.col("ds") == 9).then(10).otherwise(pl.col("ds"))
    )
    options = dict(
        models=_constant(),
        horizon=1,
        freq=1,
        windows=4,
        lags=(2,),
        refit=2,
        boxcox=True,
    )
    frozen = polars_run(data, freeze_scale=True, **options)
    np.testing.assert_allclose(
        frozen.backtest["prediction"], [_mean(i) for i in (9, 9, 12, 12)]
    )
    np.testing.assert_allclose(frozen.future["prediction"], _mean(14))
    live = polars_cv(data, **options)
    np.testing.assert_allclose(
        live["prediction"], [_mean(i) for i in (9, 11, 12, 13)]
    )


@pytest.mark.parametrize("freeze", [True, False])
def test_round_trip(tmp_path, freeze):
    """Resume transformed multilag state across updates and transferred IDs."""
    panel = pl.concat([_data(2, factor=50, name="B"), _data()])
    fitted = fit_polars(
        panel,
        boxcox=True,
        horizon=3,
        freq=1,
        lags=(1, 2),
        scale=True,
        differences=(1, 2),
        freeze_scale=freeze,
    )
    selected = fitted.subset(["B"])
    transfer = selected.transfer(_data(2, 16, factor=80, name="C"))
    transfer.update(_data(16, 17, factor=85, name="C"))
    path = tmp_path / "saved.falak"
    transfer.save(path)
    loaded = load_polars(path)
    if freeze:
        assert transfer.frozen_scale.equals(loaded.frozen_scale)
        assert transfer.frozen_scale["unit"][0] == pytest.approx(
            np.exp(np.log(80 * np.arange(3, 17)).mean())
        )
    else:
        assert loaded.frozen_scale is None
    more = _data(17, 18, factor=83, name="C")
    for new in (None, more):
        if new is not None:
            transfer.update(new)
            loaded.update(new)
        np.testing.assert_allclose(
            transfer.predict()["prediction"], loaded.predict()["prediction"]
        )


@pytest.mark.parametrize(
    "field, value", [("unit", [0]), ("exponent", [2.1]), ("boxcox", 1)]
)
def test_malformed_power(tmp_path, field, value):
    """Reject invalid power metadata even with a valid file checksum."""
    path = tmp_path / "bad.falak"
    fit_polars(_data(), horizon=1, freq=1, boxcox=True, freeze_scale=True).save(
        path
    )
    block, payload = polars_archive.read(path)
    meta = json.loads(block)
    fields = meta["plan"]["targets"] if field == "boxcox" else meta["scales"]
    fields[field] = value
    polars_archive.write(path, json.dumps(meta).encode("ascii"), payload)
    with pytest.raises(ValueError, match="archive"):
        load_polars(path)


def test_legacy_archive(tmp_path):
    """Ordinary archives retain the original transform schema."""
    path = tmp_path / "old.falak"
    fitted = fit_polars(_data(), horizon=1, freq=1, scale=True)
    fitted.save(path)
    block, _ = polars_archive.read(path)
    assert "boxcox" not in json.loads(block)["plan"]["targets"]
    assert fitted.predict().equals(load_polars(path).predict())


def test_invalid_domains():
    """Reject incompatible transformations or impossible inverse values."""
    options = dict(horizon=1, freq=1, boxcox=True)
    with pytest.raises(ValueError, match="boxcox"):
        fit_polars(_data(), log1p=True, **options)
    with pytest.raises(ValueError, match="positive"):
        fit_polars(_data(factor=0), **options)
    model = fit_polars(
        _data().with_columns(y=1e300), _constant(1e200), **options
    )
    with pytest.raises(ValueError, match="inverse domain"):
        model.predict()


def test_forecast_below_the_range():
    """Return zero where the values of a power end."""
    model = fit_polars(
        _data().with_columns(y=1),
        _constant(-2),
        horizon=1,
        freq=1,
        boxcox=True,
    )
    assert model.predict()["prediction"].to_list() == [0.0]
