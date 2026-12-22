# SPDX-License-Identifier: SUL-1.0
"""Exercise selective isolation at estimator boundaries."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors

neighbors = pytest.importorskip("sklearn.neighbors")


def _history(n=64, key="a"):
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range("2025-01-01", periods=n),
            "y": np.arange(n) / 7,
        }
    )


def _models():
    return {
        "large": forecast.regression(
            neighbors.KNeighborsRegressor(500), lags=(1,), windows=()
        ),
        "recent": forecast.model("naive"),
    }


def test_fail_fast_by_default_and_after_opt_in():
    model = forecast.Predictor(2)
    for mode in ("raise", "skip", "raise"):
        if mode == "raise":
            with pytest.raises(ValueError, match="n_neighbors"):
                model.fit(_history(), _models())
        else:
            model.fit(_history(), _models(), on_error=mode)
    assert model.model_names == ("recent", "ensemble")


def test_skip_on_predict_keeps_validation_calibration_and_archive(tmp_path):
    result = forecast.Predictor(2).fit(
        _history(),
        _models(),
        on_error="skip",
        calibration_windows=1,
        patience=1,
    )
    reference = forecast.Predictor(2).fit(
        _history(), {"recent": forecast.model("naive")}, calibration_windows=1
    )
    assert result.weights == reference.weights
    assert result.search_report.requested == 2
    assert result.search_report.completed == 1
    assert result.search_report.stopped_by is None
    pd.testing.assert_frame_equal(result.predict(), reference.predict())
    pd.testing.assert_frame_equal(
        result.validation_predictions(), reference.validation_predictions()
    )
    pd.testing.assert_frame_equal(
        result.calibration_predictions(), reference.calibration_predictions()
    )
    report = result.failed_models()
    assert reference.failed_models().empty
    assert report["model"].tolist() == ["large"]
    assert report["error"].item() == "ValueError"
    assert report["stage"].item() == "predict"
    assert "n_neighbors" in report["message"].item()
    archive = tmp_path / "predictor.zip"
    result.save(archive)
    restored = forecast.Predictor.load(archive)
    pd.testing.assert_frame_equal(restored.failed_models(), report)
    report.loc[0, "model"] = "changed"
    assert result.failed_models()["model"].item() == "large"


def test_staggered_reports_which_issue_skipped_a_model():
    data = pd.concat([_history(), _history(60, "b")], ignore_index=True)
    fit = forecast.StaggeredPredictor(forecast.Predictor(2)).fit(
        data, _models(), on_error="skip", windows=1
    )
    report = fit.failed_models()
    assert report["issue_at"].nunique() == 2
    assert report["model"].tolist() == ["large"] * 2
    assert report["n_targets"].tolist() == [1, 1]


def test_fit_error_is_included_only_during_validation(monkeypatch):
    def fail(*_args):
        raise RuntimeError("bad fit\n" + "x" * 600)

    monkeypatch.setattr(neighbors.KNeighborsRegressor, "fit", fail)
    model = forecast.Predictor(2).fit(_history(), _models(), on_error="skip")
    report = model.failed_models()
    assert report["stage"].item() == "fit"
    assert report["message"].item() == "bad fit " + "x" * 504


def test_failure_in_final_refit_leaves_previous_state_intact(monkeypatch):
    model = forecast.Predictor(2).fit(
        _history(), {"recent": forecast.model("naive")}
    )
    before = model.predict()
    original = neighbors.KNeighborsRegressor.fit

    def fail_at_end(estimator, design, labels):
        if len(labels) == 63:
            raise RuntimeError("final fit")
        return original(estimator, design, labels)

    monkeypatch.setattr(neighbors.KNeighborsRegressor, "fit", fail_at_end)
    lineup = _models()
    lineup["large"] = forecast.regression(
        neighbors.KNeighborsRegressor(1), lags=(1,), windows=()
    )
    with pytest.raises(RuntimeError, match="final fit"):
        model.fit(_history(), lineup, on_error="skip")
    pd.testing.assert_frame_equal(model.predict(), before)


def test_invalid_output_is_recorded_and_never_silently_dropped(monkeypatch):
    monkeypatch.setattr(
        neighbors.KNeighborsRegressor, "predict", lambda *_: np.array([np.nan])
    )
    with pytest.raises(ValueError, match="finite"):
        forecast.Predictor(2).fit(_history(), _models())
    model = forecast.Predictor(2).fit(_history(), _models(), on_error="skip")
    report = model.failed_models()
    assert report["model"].item() == "large"
    assert "1 missing among 1 values" in report["message"].item()


def test_release_error_is_never_silently_dropped():
    data = _history()
    data["ads"] = 2
    data["known_at"] = data["ds"] - pd.Timedelta(4, "D")
    data.loc[63, "known_at"] = data.loc[63, "ds"]
    with pytest.raises(ValueError, match="known|release|available"):
        forecast.Predictor(2, known=["ads"]).fit(
            data, _models(), on_error="skip"
        )


def test_failed_candidate_uses_time_budget_without_counting_as_completed(
    monkeypatch,
):
    ticks = iter((1, 2, 5))
    monkeypatch.setattr(_budget, "perf_counter", lambda: next(ticks))
    lineup = _models()
    lineup = {"first": forecast.model("naive"), **lineup}
    model = forecast.Predictor(2).fit(
        _history(), lineup, on_error="skip", time_limit=3
    )
    assert model.search_report == _budget.SearchReport(3, 1, 4, "time_limit")
    assert model.model_names == ("first", "ensemble")
    assert model.failed_models()["model"].item() == "large"


def test_no_completed_model_and_invalid_option_raise():
    with pytest.raises(ValueError, match="No model.*large.*n_neighbors"):
        forecast.Predictor(2).fit(
            _history(), {"large": _models()["large"]}, on_error="skip"
        )
    with pytest.raises(ValueError, match="on_error"):
        forecast.Predictor(2).fit(_history(), _models(), on_error=True)


@pytest.mark.parametrize(
    "key,change",
    [
        ("recent", {}),
        ("ensemble", {}),
        ("large", {"stage": "read_data"}),
        ("large", {"message": None}),
        ("large", {"error": ""}),
        ("large", {"extra": "ignored"}),
    ],
)
def test_reject_invalid_saved_failure_details(key, change):
    row = {"stage": "fit", "error": "RuntimeError", "message": "bad"}
    with pytest.raises(ValueError, match="failed model"):
        errors.decode({key: {**row, **change}}, {"recent"})
