# SPDX-License-Identifier: SUL-1.0
"""Round-trip the evidence for both selected and discarded trial recipes."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast


def _data():
    day = np.arange(100)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=len(day)),
            "y": day + 3 * np.cos(day),
        }
    )


def _roundtrip(result, path):
    result.save(path)
    restored = forecast.PredictorTuningResult.load(path)
    assert restored.best_model == result.best_model
    assert restored.search == result.search
    assert restored.best_params == result.best_params
    assert restored.parameters == result.parameters
    pd.testing.assert_frame_equal(restored.failures, result.failures)
    pd.testing.assert_frame_equal(restored.validation, result.validation)
    pd.testing.assert_frame_equal(
        restored.predictor.predict(), result.predictor.predict()
    )
    return restored


@pytest.mark.parametrize("direction", [False, True])
def test_roundtrip_includes_calibration(tmp_path, direction):
    result = forecast.tune_predictor(
        _data(),
        forecast.Predictor(2, metric="mae", direction=direction),
        trials=3,
        windows=2,
        calibration_windows=4,
    )
    path = tmp_path / "trials"
    restored = _roundtrip(result, path)
    assert len(restored.validation) == 3
    assert restored.search is None
    pd.testing.assert_frame_equal(
        restored.predictor.predict_quantiles(quantiles=(0.25, 0.75)),
        result.predictor.predict_quantiles(quantiles=(0.25, 0.75)),
    )
    with pytest.raises(ValueError, match="manifest"):
        forecast.PortfolioResult.load(path)


def test_failed_trial_and_patience(tmp_path):
    pytest.importorskip("optuna")

    def suggest(trial):
        return forecast.regression(Ridge(alpha=-1 if not trial.number else 1))

    result = forecast.tune_predictor(
        _data(),
        forecast.Predictor(1),
        suggest=suggest,
        trials=5,
        patience=1,
        on_error="skip",
        windows=1,
    )
    restored = _roundtrip(result, tmp_path / "trials")
    assert restored.failures.model.tolist() == ["trial-1"]
    assert restored.best_model == "trial-2"
    assert restored.search.stopped_by == "patience"


@pytest.fixture(scope="module", name="bundle")
def _bundle(tmp_path_factory):
    result = forecast.tune_predictor(
        _data(), forecast.Predictor(1, metric="mae"), trials=2, patience=2
    )
    path = tmp_path_factory.mktemp("search") / "trial"
    result.save(path)
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


@pytest.mark.parametrize(
    "alter",
    [
        lambda data: data.update(winners=data["validation"][-1]["model"]),
        lambda data: data.update(winners=["trial-1"]),
        lambda data: data["search"].update(elapsed=1234),
        lambda data: data["validation"][0].update(bias=1234),
        lambda data: data["validation"][0].update(family="extra"),
        lambda data: data.update(parameters={}),
    ],
)
def test_inconsistent_trial_evidence(bundle, tmp_path, alter):
    evidence = json.loads(bundle["search.json"])
    alter(evidence)
    path = tmp_path / "invalid"
    with zipfile.ZipFile(path, "w") as target:
        target.writestr("predictor.falak", bundle["predictor.falak"])
        target.writestr("search.json", json.dumps(evidence))
    with pytest.raises(ValueError):
        forecast.PredictorTuningResult.load(path)
