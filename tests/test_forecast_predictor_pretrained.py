# SPDX-License-Identifier: SUL-1.0
"""Deploy bundled projection models without external files or downloads."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(name="sensor", size=65):
    grid = np.arange(size)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2024-08-01", periods=size, tz="UTC"),
            "y": grid / 7 + np.sin(grid),
        }
    )


def _compare(history, model, predicted):
    expected = model(history, predicted[["unique_id", "ds"]], freq="D")
    np.testing.assert_array_equal(expected.prediction, predicted.prediction)


@pytest.mark.parametrize("variant", ["balanced", "weekly"])
def test_projection_lifecycle(variant, tmp_path):
    model = forecast.pretrained(variant)
    rows = _series()
    train = rows.iloc[:-2]
    predictor = forecast.Predictor(9).fit(
        train,
        {"frozen": model, "last": forecast.model("naive")},
        windows=2,
    )
    predictions = predictor.validation_predictions()
    selected = predictions[predictions.model == "frozen"]
    assert len(selected) == 18
    for origin, fold in selected.groupby("origin"):
        prefix = train[train.ds < pd.to_datetime(origin, utc=True)]
        _compare(prefix, model, fold)
    _compare(train, model, predictor.predict(model="frozen"))
    predictor.save(tmp_path / "saved")
    restored = forecast.Predictor.load(tmp_path / "saved")
    restored.update(rows.iloc[-2:])
    _compare(rows, model, restored.predict(model="frozen"))
    other = _series("new").tail(28).reset_index(drop=True)
    transferred = restored.transfer(other)
    _compare(other, model, transferred.predict(model="frozen"))


def test_minimum_history_is_per_series():
    rows = pd.concat([_series(), _series("short").iloc[-27:]])
    with pytest.raises(ValueError, match="28 released observations"):
        forecast.Predictor(3).fit_single(rows, forecast.pretrained())


def test_changed_coefficients_cannot_silently_replace_saved_model(tmp_path):
    path = tmp_path / "model"
    predictor = forecast.Predictor(2).fit_single(
        _series(), forecast.pretrained("weekly")
    )
    predictor.save(path)
    with zipfile.ZipFile(path) as archive:
        data = {key: archive.read(key) for key in archive.namelist()}
    info = data["0.model"]
    assert b'"weekly"' in info
    data["0.model"] = info.replace(b'"weekly"', b'"balanced"')
    with zipfile.ZipFile(path, "w") as archive:
        for key, value in data.items():
            archive.writestr(key, value)
    with pytest.raises(ValueError):
        forecast.Predictor.load(path)
