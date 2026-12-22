# SPDX-License-Identifier: SUL-1.0
"""Models too large for the format with numbers say so when they are saved."""

import functools

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import objects

pytest.importorskip("sklearn")

_NAIVE = {"one": forecast.seasonal(1), "two": forecast.seasonal(2)}


def _data():
    days = np.arange(60)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=60),
            "y": 5 + days % 7 + days / 10,
        }
    )


def _recipe():
    return forecast.regression(lags=(1, 7), windows=(), ewm=())


def _save_regression():
    fitted = forecast.fit_regression(_data(), _recipe(), horizon=2)
    return functools.partial(forecast.save_regression, fitted)


def _save_predictor():
    fitted = forecast.Predictor(2).fit(_data(), {"r": _recipe()}, windows=1)
    return fitted.save


def _save_live():
    fitted = forecast.Predictor(2, metric="mae").fit(_data(), _NAIVE, windows=2)
    return forecast.LivePredictor(fitted).save


def _save_staggered():
    base = forecast.Predictor(2, metric="mae")
    return (
        forecast.StaggeredPredictor(base).fit(_data(), _NAIVE, windows=1).save
    )


def _save_delayed():
    data = _data().assign(available_at=lambda rows: rows.ds)
    fitted = forecast.fit_delayed(data, _recipe(), origin="2025-03-03")
    return fitted.save


def _save_layered():
    run = forecast.run(_data(), _NAIVE, horizon=2, windows=8, level=None)
    return forecast.layered_ensemble(run, by=()).save


def _save_quantiles():
    models = {"trees": forecast.forest_quantiles(lags=(1,), windows=())}
    return forecast.auto_quantiles(
        _data(), models=models, horizon=2, windows=2, step=1
    ).save


def _save_selection():
    return forecast.select_quantiles(
        _data(),
        {"r": _recipe()},
        horizon=1,
        warmup_windows=9,
        calibration_windows=9,
    ).save


def _save_pipeline():
    pipe = forecast.PanelPipeline(forecast.PanelStep("boxcox"))
    return pipe.fit(_data()).fit_regression(_recipe(), horizon=2).save


def _save_encoder():
    return forecast.SequentialEncoder(position=True).fit(_data()).save


def _save_encoders():
    recipe = forecast.SequentialEncoder(position=True)
    return forecast.fit_series_encoder(_data(), recipe).save


def _save_polars(method=False):
    linear = pytest.importorskip("sklearn.linear_model")
    pl = pytest.importorskip("polars")
    fitted = forecast.fit_polars(
        pl.from_pandas(_data()),
        {"ridge": linear.Ridge()},
        freq="D",
        horizon=2,
        lags=(1, 7),
    )
    # The method calls the function, which is one more step in between.
    if method:
        return fitted.save
    return functools.partial(forecast.save_polars, fitted)


@pytest.mark.parametrize(
    "build, limit",
    [
        (_save_regression, "persistence._MAX_DATA"),
        (_save_regression, "persistence._MAX_HEADER"),
        (_save_predictor, "_predictor_io._LIMIT"),
        (_save_live, "_live_archive._JOURNAL_LIMIT"),
        (_save_staggered, "_staggered_archive._LIMIT"),
        (_save_delayed, "_predictor_io._LIMIT"),
        (_save_layered, "_layered_archive._LIMIT"),
        (_save_quantiles, "_auto_quantiles_io._LIMIT"),
        (_save_selection, "_quantile_selection_io._MAX_METADATA"),
        (_save_pipeline, "_pipeline_archive._MAX_HEADER"),
        (_save_encoder, "_encoder_archive._MAX_BYTES"),
        (_save_encoders, "_series_encoder_archive._MAX_BYTES"),
        (_save_polars, "polars_archive._MAX_DATA"),
        (_save_polars, "polars_archive._MAX_HEADER"),
        (functools.partial(_save_polars, True), "polars_archive._MAX_DATA"),
    ],
)
def test_a_large_model_warns_before_it_stores_objects(
    build, limit, tmp_path, monkeypatch
):
    """A file that needs trust must not replace a safe one without a word."""
    save = build()
    path = tmp_path / "big.falak"
    save(path)
    assert not objects.stored(path)
    monkeypatch.setattr(f"falak_ml.forecast.{limit}", 1)
    with pytest.warns(UserWarning, match=r"big\.falak.*trusted=True") as seen:
        save(path)
    assert [item.filename for item in seen] == [__file__]
    assert objects.stored(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        save(path, data_only=True)
    assert path.read_bytes() == before


def test_a_large_predictor_learns_how_to_get_smaller(tmp_path, monkeypatch):
    """Both the warning and the error of data_only name a way out."""
    save = _save_predictor()
    monkeypatch.setattr("falak_ml.forecast._predictor_io._LIMIT", 1)
    advice = "limit of PredictorStore.*compact_predictor"
    with pytest.warns(UserWarning, match=advice):
        save(tmp_path / "big.falak")
    with pytest.raises(ValueError, match=advice):
        save(tmp_path / "big.falak", data_only=True)
