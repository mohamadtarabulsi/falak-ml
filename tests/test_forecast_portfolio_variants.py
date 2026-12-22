# SPDX-License-Identifier: SUL-1.0
"""Exercise promotion, deadlines and late failures on released forecasts."""

import dataclasses
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import _budget
from falak_ml.forecast import _predictor_fit as fitting


def _data():
    source = Path(__file__).parents[1] / "examples" / "daily.csv"
    return pd.read_csv(source, parse_dates=["ds"])


def _search(**options):
    return forecast.tune_portfolio(
        _data(),
        forecast.Predictor(2, metric="mae", direction=True),
        families=forecast.auto_search(("linear", "ridge"), differences=False),
        trials=5,
        windows=1,
        ensemble_windows=2,
        calibration_windows=3,
        **options,
    )


def test_round_robin_variants_and_full_evidence(tmp_path):
    result = _search(variants_per_family=2)
    assert tuple(result.winners) == ("linear", "ridge", "linear_2", "ridge_2")
    for family in result.family_order:
        promoted = result.validation.query("family == @family").model.tolist()
        assert result.winners[family] == promoted[0]
        assert result.winners[f"{family}_2"] == promoted[1]
    fitted = result.predictor
    assert len(fitted.validation_predictions()) == 2 * 2 * 2 * 5
    assert len(fitted.calibration_predictions()) == 2 * 2 * 3 * 5
    assert "miss_rate" in fitted.leaderboard()
    path = tmp_path / "portfolio"
    result.save(path)
    restored = forecast.PortfolioResult.load(path)
    assert restored.variants_per_family == 2
    assert restored.family_order == ("linear", "ridge")
    assert restored.winners == result.winners
    assert restored.best_params == result.best_params
    pd.testing.assert_frame_equal(
        restored.predictor.predict_quantiles(quantiles=(0.25, 0.75)),
        fitted.predict_quantiles(quantiles=(0.25, 0.75)),
    )
    wrong = dataclasses.replace(result, variants_per_family=1)
    with pytest.raises(ValueError, match="portfolio winners"):
        wrong.save(path, data_only=True)
    assert forecast.PortfolioResult.load(path).winners == result.winners


def test_deployment_uses_same_deadline(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr(_budget, "perf_counter", lambda: clock[0])
    original = fitting.Config.refit

    def refit(*args, **kwargs):
        clock[0] += 5
        return original(*args, **kwargs)

    monkeypatch.setattr(fitting.Config, "refit", refit)
    result = _search(variants_per_family=3, time_limit=8)
    assert result.search.completed == 5
    assert result.search.elapsed == 0
    assert tuple(result.winners) == ("linear", "ridge")
    report = result.predictor.search_report
    assert report.requested == 5 and report.completed == 2
    assert report.elapsed == 10 and report.stopped_by == "time_limit"
    assert not result.predictor.calibration_predictions().empty
    result.save(tmp_path / "partial")
    restored = forecast.PortfolioResult.load(tmp_path / "partial")
    assert restored.predictor.search_report == report


def test_reserve_time_for_later_stages(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(_budget, "perf_counter", lambda: clock[0])
    original = fitting._backtests  # pylint: disable=protected-access

    def backtests(*args, **kwargs):
        clock[0] += args[2]
        return original(*args, **kwargs)

    monkeypatch.setattr(fitting, "_backtests", backtests)
    # Five search windows and twelve later windows/refits give the
    # search 5/17 of the total time. Two trials take two seconds.
    result = _search(time_limit=6)
    assert result.search.completed == 2
    assert result.search.stopped_by == "time_limit"
    assert result.search.elapsed == 2
    assert tuple(result.winners) == ("linear",)
    assert result.predictor.search_report.elapsed == 7


def _ridge(alpha):
    return forecast.regression(
        Ridge(alpha=alpha),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )


def test_suffix_collision():
    pytest.importorskip("optuna")
    result = forecast.tune_portfolio(
        _data(),
        forecast.Predictor(1),
        families={"x": lambda _: _ridge(1), "x_2": lambda _: _ridge(2)},
        trials=3,
        variants_per_family=3,
        windows=1,
        ensemble_windows=1,
    )
    assert tuple(result.winners) == ("x", "x_2", "x_2_")
    assert set(result.winners.values()) == {"trial-1", "trial-2", "trial-3"}


@pytest.mark.parametrize("missing", [0, 2, 4])
def test_isolate_late_estimator_failure(monkeypatch, tmp_path, missing):
    """Fail at full refit, calibration, or the last selection window."""
    pytest.importorskip("optuna")
    data = _data()
    original = Ridge.fit

    def fit(self, design, targets, **kwargs):
        if self.alpha == 2 and len(targets) == len(data) - 2 - missing:
            raise ValueError("late estimator failure")
        return original(self, design, targets, **kwargs)

    monkeypatch.setattr(Ridge, "fit", fit)

    def tune(on_error, include_good=True):
        families = {"bad": lambda _: _ridge(2)}
        if include_good:
            families["good"] = lambda _: _ridge(1)
        return forecast.tune_portfolio(
            data,
            forecast.Predictor(1),
            families=families,
            trials=len(families),
            windows=1,
            ensemble_windows=2,
            calibration_windows=1,
            on_error=on_error,
            time_limit=300,
        )

    with pytest.raises(ValueError, match="late estimator failure"):
        tune("raise")
    message = "No portfolio member .*'bad' failed in fit with ValueError: late"
    with pytest.raises(ValueError, match=message):
        tune("skip", include_good=False)
    result = tune("skip")
    assert result.failures.empty
    assert result.winners == {"good": "trial-2"}
    assert result.predictor.weights == {"good": 1.0}
    assert result.predictor.failed_models().to_dict("records") == [
        dict(
            model="bad",
            stage="fit",
            error="ValueError",
            message="late estimator failure",
        )
    ]
    result.save(tmp_path / "recovered")
    saved = forecast.PortfolioResult.load(tmp_path / "recovered").predictor
    assert saved.model_names == ("good", "ensemble")
    assert set(saved.validation_predictions().model) == set(saved.model_names)
    assert set(saved.calibration_predictions().model) == set(saved.model_names)
    pd.testing.assert_frame_equal(
        saved.failed_models(), result.predictor.failed_models()
    )
    assert np.isfinite(saved.predict().prediction).all()


@pytest.mark.parametrize("invalid", [0, -2, True, 1.5])
def test_invalid_variant_limit(invalid):
    with pytest.raises(ValueError, match="variants_per_family"):
        _search(variants_per_family=invalid)


def test_load_original_one_winner_format(tmp_path):
    result = _search()
    path = tmp_path / "portfolio"
    result.save(path)
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read("search.json"))
        predictor = archive.read("predictor.falak")
    metadata["version"] = "falak-portfolio-1"
    del metadata["variants_per_family"], metadata["family_order"]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("search.json", json.dumps(metadata))
        archive.writestr("predictor.falak", predictor)
    restored = forecast.PortfolioResult.load(path)
    assert restored.winners == result.winners
    assert restored.variants_per_family == 1
    pd.testing.assert_frame_equal(
        restored.predictor.predict(), result.predictor.predict()
    )
