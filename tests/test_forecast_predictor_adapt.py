# SPDX-License-Identifier: SUL-1.0
"""Checks adaptation on a later panel with unobserved series."""

import json
import zipfile

import pandas as pd
import pytest

from falak_ml.forecast import Predictor, PredictorStore, model, regression
from falak_ml.forecast.predictor_adapt import adapt_predictor


@pytest.fixture(name="panels")
def panels_fixture():
    """Make a seasonal source and a later trending series."""
    data = pd.DataFrame(
        dict(
            ds=pd.date_range("2024-01-01", periods=40),
            unique_id="a",
            y=[0, 5] * 20,
        )
    )
    source = Predictor(2, metric="mae").fit(
        data,
        {"naive": model("naive"), "week": model("seasonal", period=2)},
        windows=3,
        calibration_windows=2,
    )
    target = data.assign(
        ds=pd.date_range("2024-02-01", periods=40),
        unique_id="b",
        y=range(40),
    )
    return source, target


def test_adaptation_reselects_without_changing_source(panels, tmp_path):
    source, target = panels
    fitted = adapt_predictor(source, target, windows=3)
    assert source.weights == {"naive": 0.0, "week": 1.0}
    assert fitted.weights == {"naive": 1.0, "week": 0.0}
    assert fitted.predict()["prediction"].tolist() == [39.0, 39.0]
    assert set(fitted.predict()["unique_id"]) == {"b"}
    assert set(source.predict()["unique_id"]) == {"a"}
    assert len(source.predict_intervals(level=0.5, by=()))
    with pytest.raises(ValueError):
        fitted.predict_intervals(level=0.5, by=())
    report = fitted.validation_predictions()
    assert report["origin"].nunique() == 3
    assert set(report["unique_id"]) == {"b"}
    path = tmp_path / "target.zip"
    fitted.save(path)
    restored = Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict(), fitted.predict())
    pd.testing.assert_frame_equal(restored.validation_predictions(), report)
    with PredictorStore(path) as store:
        pd.testing.assert_frame_equal(store.predict(), fitted.predict())


def test_adaptation_requires_new_series_and_later_windows(panels):
    source, target = panels
    with pytest.raises(ValueError):
        adapt_predictor(source, target.assign(unique_id="a"), windows=3)
    with pytest.raises(ValueError):
        adapt_predictor(
            source,
            target.assign(ds=pd.date_range("2023-01-01", periods=40)),
            windows=3,
        )
    with pytest.raises(ValueError):
        adapt_predictor(source, target, windows=30)


def test_adaptation_respects_delayed_release(panels):
    source, target = panels
    target["available_at"] = target["ds"]
    target.loc[33, "available_at"] = target.loc[34, "ds"]
    with pytest.raises(ValueError):
        adapt_predictor(source, target, windows=3)


@pytest.mark.parametrize(
    "field", ["actual", "reference", "ds", "available_at", "counts"]
)
def test_inconsistent_transfer_evidence_rejected(panels, tmp_path, field):
    source, target = panels
    fitted = adapt_predictor(source, target, windows=3)
    path = tmp_path / "target.zip"
    fitted.save(path)
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files["predictor.json"])
    evidence = manifest["validation"]
    if field == "counts":
        manifest[field] = {"week": 10}
    else:
        column = evidence["columns"].index(field)
        if field in ("actual", "reference"):
            evidence["data"][0][column] += 1.0
        else:
            evidence["data"][0][column] = "2025-05-01T00:00:00"
    files["predictor.json"] = json.dumps(manifest)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError):
        Predictor.load(path)
    with pytest.raises(ValueError):
        with PredictorStore(path) as store:
            store.predict()


def test_frozen_regression_overlapping_windows(panels, tmp_path):
    pytest.importorskip("sklearn")
    _, target = panels
    data = target.assign(
        unique_id="a",
        ds=pd.date_range("2024-01-01", periods=40),
        y=[x**2 for x in range(40)],
    )
    source = Predictor(2, metric="mae").fit(
        data,
        {"direct": regression(strategy="direct"), "last": model("naive")},
        windows=3,
    )
    other = target.iloc[3:].assign(unique_id="c", y=range(100, 137))
    frame = pd.concat([target, other], ignore_index=True)
    fitted = adapt_predictor(source, frame, windows=3, step=1, ensemble_size=3)
    actual = fitted.validation_predictions()
    comparison = source.panel_predictions(frame, windows=3, step=1)

    def predictions(rows):
        return (
            rows.loc[rows["model"] == "direct"]
            .set_index(["unique_id", "origin", "horizon"])["prediction"]
            .sort_index()
        )

    pd.testing.assert_series_equal(predictions(actual), predictions(comparison))
    perturbed = frame.copy()
    perturbed.loc[perturbed["ds"] == frame["ds"].max(), "y"] = -99999
    changed = adapt_predictor(source, perturbed, windows=3, step=1)
    pd.testing.assert_series_equal(
        predictions(actual), predictions(changed.validation_predictions())
    )
    path = tmp_path / "multi.zip"
    fitted.save(path)
    pd.testing.assert_frame_equal(
        Predictor.load(path).predict(), fitted.predict()
    )
