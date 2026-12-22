# SPDX-License-Identifier: SUL-1.0
"""Several processes give the forecasts, warnings and errors of one."""

import functools
import multiprocessing
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _forest_steps
from falak_ml.forecast import _fit_costs
from falak_ml.forecast import _model_costs
from falak_ml.forecast import _refit_schedule
from falak_ml.forecast import _side_by_side

ensemble = pytest.importorskip("sklearn.ensemble")


def _data():
    steps = np.arange(80)
    rng = np.random.default_rng(0)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": pd.date_range("2025-01-01", periods=len(steps)),
                    "y": level
                    + 5 * np.sin(steps / 7 * 2 * np.pi)
                    + rng.normal(size=len(steps)),
                }
            )
            for name, level in (("a", 20), ("b", 40))
        ],
        ignore_index=True,
    )


def _trees(**options):
    return ensemble.HistGradientBoostingRegressor(max_iter=5, **options)


@pytest.fixture(name="taken")
def fixture_taken(monkeypatch):
    """Uses two processes for any amount of work and counts their results."""
    monkeypatch.setattr(_side_by_side, "_COLD", 0.0)
    monkeypatch.setattr(_side_by_side, "_WARM", 0.0)
    monkeypatch.setattr(joblib, "cpu_count", lambda *args, **kwargs: 2)
    counts = []
    # pylint: disable=protected-access
    original = _side_by_side.Ahead.take

    def take(self, index):
        call = self._calls[index]

        def here():
            counts[-1] = "here"
            return call()

        self._calls[index] = here
        counts.append("elsewhere")
        return original(self, index)

    monkeypatch.setattr(_side_by_side.Ahead, "take", take)
    return counts


def _fit(models, **options):
    predictor = forecast.Predictor(3, metric="mae")
    return predictor.fit(
        _data(), models, windows=3, calibration_windows=2, **options
    )


@pytest.mark.parametrize("refit", [True, 2])
def test_processes_do_not_change_a_fit(taken, monkeypatch, refit):
    models = {
        "direct": forecast.regression(_trees(), strategy="direct"),
        "smooth": forecast.model("auto_ets"),
        "ridge": forecast.regression(),
    }
    several = _fit(models, validation_refit=refit)
    # Every date or refit block of two candidates, then three final models.
    dates = 3 if refit is True else 2
    assert taken == ["elsewhere"] * (dates + 3 + 2 + 2 + 3)
    monkeypatch.setattr(_side_by_side, "processes", lambda: 1)
    single = _fit(models, validation_refit=refit)
    assert len(taken) == dates + 10
    for name in (
        "validation_predictions",
        "calibration_predictions",
        "leaderboard",
        "predict",
        "predict_intervals",
    ):
        pd.testing.assert_frame_equal(
            getattr(several, name)(),
            getattr(single, name)(),
            check_exact=True,
        )
    seconds = several.fit_summary()[["validation_seconds", "refit_seconds"]]
    assert (seconds.dropna() > 0).all(axis=None)


def test_lag_regressions_can_go_to_processes_too(taken):
    models = {"lags": forecast.lag_regression(_trees(), lags=(1, 7))}
    rows = _fit(models).validation_predictions()
    assert "elsewhere" in taken
    with joblib.parallel_config(n_jobs=1):
        pd.testing.assert_frame_equal(
            rows, _fit(models).validation_predictions()
        )


def test_groups_of_series_go_to_processes(taken, monkeypatch):
    """A slow model of single series also forecasts new dates in groups."""
    models = {"smooth": forecast.model("auto_ets")}
    options = dict(windows=2, calibration_windows=0)
    single = forecast.Predictor(3).fit(_data(), models, **options)
    single = single.validation_predictions(), single.predict()
    del taken[:]
    monkeypatch.setattr(_model_costs, "_CALL", 1e-9)
    several = forecast.Predictor(3).fit(_data(), models, **options)
    # Each of the two series alone, at each of two dates.
    assert taken == ["elsewhere"] * 4
    pd.testing.assert_frame_equal(
        several.validation_predictions(), single[0], check_exact=True
    )
    pd.testing.assert_frame_equal(
        several.predict(), single[1], check_exact=True
    )
    assert taken == ["elsewhere"] * 6


def test_long_tables_keep_pooled_models_here():
    """Per-series models carry only their own rows to another process."""
    rows = _fit_costs.ROWS + 1
    trees = forecast.regression(_trees())
    assert _model_costs.one_date(trees, rows - 1, 3) > 0
    assert _model_costs.one_date(trees, rows, 3) == 0
    assert _model_costs.one_date(forecast.model("auto_ets"), rows, 3) > 100


def test_calls_cover_more_series_of_a_quick_model():
    """A call should take about a second, whatever the model."""
    history = pd.DataFrame({"unique_id": np.repeat(np.arange(500), 100)})
    assert _model_costs.series(forecast.model("auto_ets"), history) == 10
    assert _model_costs.series(forecast.model("ets"), history) == 500
    assert _model_costs.series(forecast.model("naive"), history) is None


def test_a_failing_candidate_is_reported_as_before(taken):
    """The error is raised again here, where it can be recorded."""
    broken = forecast.regression(_trees(max_leaf_nodes=1), strategy="direct")
    models = {"broken": broken, "naive": forecast.model("naive")}
    fitted = _fit(models, on_error="skip")
    assert taken == ["here"]
    failure = fitted.failed_models().set_index("model").loc["broken"]
    assert failure["stage"] == "fit" and "max_leaf_nodes" in failure["message"]
    with pytest.raises(ValueError, match="max_leaf_nodes"):
        _fit(models)


def _warn(value):
    warnings.warn("careful", RuntimeWarning)
    return value


def _crash(value):
    """Ends any process except the one that runs the tests."""
    if multiprocessing.parent_process() is not None:
        os._exit(1)  # pylint: disable=protected-access
    return value


def _take_all(calls):
    waiting = _side_by_side.Ahead(calls, 2)
    return [waiting.take(index)[0] for index in range(len(calls))]


def test_warnings_arrive_in_the_calling_process():
    calls = [functools.partial(_warn, value) for value in range(3)]
    with pytest.warns(RuntimeWarning, match="careful"):
        assert _take_all(calls) == [0, 1, 2]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_crash_leaves_the_work_to_this_process():
    calls = [functools.partial(_crash, value) for value in range(4)]
    assert _take_all(calls) == [0, 1, 2, 3]


def test_little_work_starts_no_processes(monkeypatch):
    monkeypatch.setattr(_side_by_side, "processes", lambda: 4)
    calls = [functools.partial(int, 1)] * 4
    assert _side_by_side.ahead(calls, 0.5) is None
    assert _side_by_side.ahead(calls[:1], 100.0) is None


def test_the_caller_decides_about_processors():
    assert _side_by_side.processes() == 1
    with joblib.parallel_config(n_jobs=3):
        assert _side_by_side.processes() == 3


class _Mine(ensemble.HistGradientBoostingRegressor):
    """A model whose code belongs to the user."""


def test_only_known_slow_models_leave_the_process():
    cost = functools.partial(_model_costs.one_date, rows=1000, horizon=4)
    trees = forecast.regression(_trees())
    direct = forecast.regression(_trees(), strategy="direct")
    assert cost(direct) == 4 * cost(trees) > 0
    assert cost(forecast.model("auto_ets")) > 0
    for model in (
        forecast.regression(),
        forecast.regression(_Mine()),
        forecast.regression(_trees(), transforms={3: np.median}),
        forecast.model("naive"),
        lambda history, future, freq: future,
    ):
        assert cost(model) == 0
    boosting = pytest.importorskip("lightgbm")
    assert cost(forecast.regression(boosting.LGBMRegressor(n_jobs=1))) > 0
    assert cost(forecast.regression(boosting.LGBMRegressor(n_jobs=4))) == 0


def test_blocks_start_at_each_refit():
    assert _refit_schedule.blocks([1, 2, 3], True) == [[1], [2], [3]]
    assert _refit_schedule.blocks([1, 2, 3], 2) == [[1, 2], [3]]
    assert _refit_schedule.blocks([1, 2, 3], False) == [[1, 2, 3]]


@pytest.mark.parametrize(
    "kind", [ensemble.ExtraTreesRegressor, ensemble.RandomForestRegressor]
)
def test_forest_steps_equal_the_library(kind, monkeypatch):
    rng = np.random.default_rng(0)
    design = rng.normal(size=(200, 4))
    targets = design @ [1.0, 2.0, 0.0, -1.0]
    model = kind(20, random_state=0).fit(design, targets)
    rows = rng.normal(size=(7, 4))
    expected = model.predict(rows)
    with monkeypatch.context() as patch:
        # The trees must answer without the slower way of the library.
        patch.delattr(kind.__base__, "predict")
        np.testing.assert_array_equal(
            _forest_steps.predict(model, rows), expected
        )
    rows[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        _forest_steps.predict(model, rows)
    with pytest.raises(ValueError, match="features"):
        _forest_steps.predict(model, rows[1:, :2])
