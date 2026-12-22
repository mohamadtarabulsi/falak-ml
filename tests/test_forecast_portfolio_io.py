# SPDX-License-Identifier: SUL-1.0
"""Preserve trial-level evidence and its independently fitted ensemble."""

import dataclasses
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast


def _data():
    t = np.arange(100)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=len(t)),
            "y": t + np.sin(t) * 0.5,
        }
    )


def _roundtrip(result, path):
    result.save(path)
    restored = forecast.PortfolioResult.load(path)
    assert restored.search == result.search
    assert restored.best_params == result.best_params
    assert restored.parameters == result.parameters
    assert restored.winners == result.winners
    pd.testing.assert_frame_equal(restored.failures, result.failures)
    pd.testing.assert_frame_equal(restored.validation, result.validation)
    pd.testing.assert_frame_equal(
        restored.predictor.predict(), result.predictor.predict()
    )
    pd.testing.assert_frame_equal(
        restored.predictor.validation_predictions(),
        result.predictor.validation_predictions(),
    )
    return restored


def test_direction_and_calibration_evidence(tmp_path):
    result = forecast.tune_portfolio(
        _data(),
        forecast.Predictor(2, metric="mae", direction=True),
        families=forecast.auto_search(("ridge", "linear"), differences=False),
        windows=1,
        ensemble_windows=1,
        calibration_windows=4,
        trials=4,
    )
    restored = _roundtrip(result, tmp_path / "portfolio")
    assert restored.search is None
    assert len(restored.parameters) > len(restored.winners) == 2
    pd.testing.assert_frame_equal(
        result.predictor.predict_quantiles(quantiles=(0.25, 0.75)),
        restored.predictor.predict_quantiles(quantiles=(0.25, 0.75)),
    )
    pd.testing.assert_frame_equal(
        result.predictor.refit_full().predict(),
        restored.predictor.refit_full().predict(),
    )


def test_failure_evidence_with_budget(tmp_path):
    pytest.importorskip("optuna")
    result = forecast.tune_portfolio(
        _data(),
        forecast.Predictor(1),
        families={
            "invalid": lambda _: forecast.regression(Ridge(alpha=-1)),
            "good": lambda _: forecast.regression(),
        },
        windows=1,
        ensemble_windows=1,
        on_error="skip",
        trials=2,
        patience=2,
    )
    restored = _roundtrip(result, tmp_path / "portfolio")
    assert restored.failures.model.tolist() == ["trial-1"]
    assert restored.winners == {"good": "trial-2"}
    assert restored.search.completed == 1


@pytest.fixture(scope="module", name="bundle")
def _bundle(tmp_path_factory):
    result = forecast.tune_portfolio(
        _data(), forecast.Predictor(1), trials=4, time_limit=1e-20
    )
    path = tmp_path_factory.mktemp("search") / "portfolio"
    restored = _roundtrip(result, path)
    assert restored.search.stopped_by == "time_limit"
    with zipfile.ZipFile(path) as source:
        return {key: source.read(key) for key in source.namelist()}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.update(version=2),
        lambda data: data.update(predictor_sha256="0" * 64),
        lambda data: data.update(parameters={}),
        lambda data: data.update(parameters={"trial-2": {}}),
        lambda data: data.update(parameters={"trial-1": {"nested": []}}),
        lambda data: data.update(winners={}),
        lambda data: data.update(failures=[]),
        lambda data: data.update(failures={"trial-1": {}}),
        lambda data: data.update(validation=[]),
        lambda data: data["validation"][0].update(n=-1),
        lambda data: data["validation"][0].update(model="other"),
        lambda data: data["validation"][0].update(family="other"),
        lambda data: data["validation"][0].update(mae=float("nan")),
        lambda data: data["validation"][0].update(coverage=1),
        lambda data: data["validation"][0].pop("family"),
        lambda data: data["search"].update(completed=2),
        lambda data: data["search"].update(elapsed=-1),
        lambda data: data["search"].update(stopped_by=None),
        lambda data: data["search"].update(stopped_by="bad"),
    ],
)
def test_invalid_search_manifest(tmp_path, bundle, mutate):
    path = tmp_path / "invalid"
    data = json.loads(bundle["search.json"])
    mutate(data)
    with zipfile.ZipFile(path, "w") as bad:
        bad.writestr("search.json", json.dumps(data))
        bad.writestr("predictor.falak", bundle["predictor.falak"])
    with pytest.raises(ValueError):
        forecast.PortfolioResult.load(path)


def test_duplicate_report_and_unexpected_members(tmp_path, bundle):
    path = tmp_path / "invalid"
    with zipfile.ZipFile(path, "w") as bad:
        bad.writestr("search.json", '{"version":1,"version":2}')
        bad.writestr("predictor.falak", bundle["predictor.falak"])
    with pytest.raises(ValueError):
        forecast.PortfolioResult.load(path)
    with zipfile.ZipFile(path, "a") as bad:
        bad.writestr("extra.txt", b"")
    with pytest.raises(ValueError):
        forecast.PortfolioResult.load(path)


def test_atomic_on_inconsistent_report(tmp_path, bundle):
    path = tmp_path / "portfolio"
    with zipfile.ZipFile(path, "w") as target:
        for name, content in bundle.items():
            target.writestr(name, content)
    restored = forecast.PortfolioResult.load(path)
    original = path.read_bytes()
    with pytest.raises(ValueError):
        dataclasses.replace(restored, winners={}).save(path, data_only=True)
    assert original == path.read_bytes()
