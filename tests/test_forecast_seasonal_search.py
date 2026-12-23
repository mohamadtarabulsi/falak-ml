# SPDX-License-Identifier: SUL-1.0
"""Seasonal search under short, irregularly released and revised histories."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _observed
from falak_ml.forecast._seasonal_search import (
    _CalendarModel,
    _lags,
    _smoothing,
)


def _daily(count=50):
    """Creates a weekly cycle with a slowly rising level."""
    dates = pd.date_range("2024-01-01", periods=count)
    values = np.arange(count)
    return pd.DataFrame({"ds": dates, "y": 10 + values / 3 + values % 7})


def _delayed():
    data = _daily()
    return data.assign(available_at=data.ds + pd.Timedelta(1, "D"))


def test_holdout_changes_do_not_move_search_space():
    """Hides revised and negative targets from the search including setup."""
    data = _delayed()
    preset = forecast.seasonal_search(("ridge", "svr"), nonnegative=True)
    options = dict(
        horizon=3,
        windows=4,
        step=1,
        holdout=1,
        suggest=preset,
        seed=40,
        trials=4,
    )
    result = forecast.tune(data, **options)
    assert [p["model"] for p in result.parameters.values()] == [
        "ridge",
        "svr",
    ] * 2
    # The earliest validation origin has 42 labels. The fourth lead
    # includes a one-day publication bridge. Keep two training labels.
    assert {p["history_limit"] for p in result.parameters.values()} == {37}
    winner = preset.replay(result.best_params)
    pd.testing.assert_frame_equal(
        forecast.predict(data, result.best, horizon=3),
        forecast.predict(data, {result.best_model: winner}, horizon=3),
    )
    data.loc[data.available_at >= result.cutoff, "y"] = -1000
    changed = forecast.tune(data, **options)
    assert changed.parameters == result.parameters
    pd.testing.assert_frame_equal(changed.validation, result.validation)
    assert changed.holdout.mae.item() > result.holdout.mae.item()


@pytest.mark.parametrize(
    ("strategy", "limit"), [("direct", 1), ("stacked", 1), ("recursive", 4)]
)
def test_reduces_features_to_fit_history(strategy, limit):
    """Leaves seven neighbors even for the latest direct or stacked lead."""
    search = forecast.seasonal_search(
        "knn", season_length=60, strategies=(strategy,)
    )
    result = forecast.tune(
        _delayed(),
        horizon=3,
        windows=2,
        holdout=1,
        max_history=11,
        suggest=search,
        trials=2,
        seed=40,
    )
    for params in result.parameters.values():
        assert params["history_limit"] == limit
        assert params["lags"] == "1"
        assert params["smoothing"] in {"none", "ewm"}
        if limit == 1:
            assert params["target"] in {"raw", "standard"}


def test_known_input_releases_limit_training():
    """Keeps the last two eligible observations even with missing origins."""
    data = _daily(40)
    data["discount"] = data.ds.dt.day_of_week
    data["known_at"] = data.ds - pd.Timedelta(7, "D")
    data.loc[31:33, "known_at"] = data.ds
    result = forecast.tune(
        data,
        horizon=2,
        windows=2,
        holdout=1,
        known=["discount"],
        suggest=forecast.seasonal_search("ridge", strategies=("direct",)),
        trials=2,
    )
    # At the first origin the last three prices were unavailable at their
    # own training origins. The final two usable labels are at 29 and 30.
    assert result.best_params["history_limit"] == 28
    data.loc[:33, "known_at"] = data.ds
    with pytest.raises(ValueError, match="eligible training"):
        forecast.tune(
            data,
            horizon=2,
            windows=2,
            holdout=1,
            known=["discount"],
            suggest=forecast.seasonal_search("ridge"),
            trials=1,
        )


def test_rebuilds_stacked_transforms_and_horizon_windows():
    """A two-week forecast must invert both differences and the logarithm."""
    data = _daily(70)
    cycle = np.array([1, 5, 7, 2, 4, 8, 15])
    data["y"] = np.tile(cycle, 10)
    params = {
        "season_length": 7,
        "horizon": 14,
        "history_limit": 55,
        "model": "ridge",
        "ridge.alpha": 1.0,
        "calendar": True,
        "target": "log1p_first_seasonal",
        "smoothing": "seasonal_horizon",
        "lags": "7,14",
        "strategy": "direct",
    }
    search = forecast.seasonal_search("ridge", nonnegative=True)
    result = forecast.predict(
        data, {"weekly": search.replay(params)}, horizon=14
    )
    np.testing.assert_allclose(result.prediction, np.tile(cycle, 2))
    for changed in [
        {"season_length": 24},
        {"history_limit": 22},
        {"lags": "7,15"},
        {"smoothing": "unknown"},
    ]:
        with pytest.raises(ValueError, match="parameter"):
            search.replay({**params, **changed})
    with pytest.raises(ValueError, match="target"):
        forecast.seasonal_search("ridge").replay(params)


def test_seasonal_study_resume():
    """Restores fixed distributions when an adaptive search resumes."""
    optuna = pytest.importorskip("optuna")
    options = dict(
        horizon=2,
        windows=2,
        holdout=1,
        suggest=forecast.seasonal_search(
            "ridge", season_length=1, sampler="tpe", differences=False
        ),
        storage=optuna.storages.InMemoryStorage(),
        study_name="daily",
    )
    result = forecast.tune(_daily(), trials=2, **options)
    resumed = forecast.tune(_daily(), trials=3, resume=True, **options)
    assert len(resumed.parameters) == 3
    assert resumed.parameters["trial-1"] == result.best_params
    study = optuna.load_study(
        study_name="daily::ridge", storage=options["storage"]
    )
    assert len(study.trials) == 4
    assert all(
        p["target"] in {"raw", "standard"} for p in resumed.parameters.values()
    )


def test_invalid_arguments():
    with pytest.raises(ValueError, match="nonnegative"):
        forecast.seasonal_search(nonnegative=1)
    search = forecast.seasonal_search("ridge")
    with pytest.raises(ValueError, match="tune or replay"):
        search(None)
    with pytest.raises(TypeError, match="mapping"):
        search.replay(None)
    with pytest.raises(ValueError, match="horizon"):
        search.replay({})
    with pytest.raises(ValueError, match="eligible training"):
        forecast.tune(
            _delayed(),
            horizon=3,
            windows=2,
            holdout=1,
            max_history=5,
            suggest=search,
            trials=1,
        )


def test_complete_windows_end_at_the_requested_lag():
    """Checks lag offsets against an explicit sequence of observations."""
    data = np.arange(1, 41).reshape(2, 20)
    windows = _smoothing(7, 14, 20)["seasonal_horizon"]
    assert sorted(windows) == [13, 20]
    np.testing.assert_array_equal(windows[13](data[:, -13:]), [11, 31])
    np.testing.assert_array_equal(windows[20](data), [4, 24])
    assert "seasonal_horizon" not in _smoothing(7, 14, 19)
    assert "seasonal" not in _smoothing(7, 14, 12)


def test_calendar_preserves_user_columns():
    """Uses ISO weeks and calendar years even across a year boundary."""
    data = pd.DataFrame(
        {
            "ds": pd.to_datetime(["2021-01-01", "2021-01-04"]),
            "_falak_week": [11, 12],
        }
    )

    def capture(history, future, *, freq):
        assert freq == "D"
        pd.testing.assert_frame_equal(history, future)
        return history

    calendar = _CalendarModel(capture, ("week", "year"))
    result = calendar(data, data, freq="D")
    assert result["_falak_week"].tolist() == [11, 12]
    assert result["__falak_week"].tolist() == [53, 1]
    assert result["_falak_year"].tolist() == [2021, 2021]
    assert "__falak_week" not in data


def test_dense_seasonal_lags_are_bounded():
    """Supports hourly weekly profiles without duplicate design choices."""
    choices = _lags(24, 168, 168)
    assert len(choices) == 6
    assert tuple(range(1, 25)) in choices.values()
    assert tuple(range(24, 169, 24)) in choices.values()
    assert (24, 168) in choices.values()
    assert (168,) in choices.values()
    assert (168,) not in _lags(24, 168, 167).values()
    assert _lags(1, 10000, 10000) == {
        "1": (1,),
        "10000": (10000,),
        "1,10000": (1, 10000),
    }


def test_replayed_calendar_with_unequal_histories_and_static_features():
    """Retains calendar inputs and a user-owned feature of the same name."""
    observations = _daily()
    observations["unique_id"] = "north"
    observations["_falak_weekday"] = 2
    other = observations.iloc[15:].assign(unique_id="south", _falak_weekday=4)
    data = pd.concat([observations, other])
    panel = _observed.prepare(
        data, "D", (), (), ("_falak_weekday",), (), allow_unequal_starts=True
    )
    history, future = panel.window(panel.next_date, 2)
    model = forecast.regression(lags=(1,), windows=(), calendar=False)
    calendar = _CalendarModel(model, ("weekday",))
    actual = calendar(history, future, freq="D")

    # A caller supplying the same weekday as an explicit known feature
    # should get identical predictions from the pooled regression.
    for frame in (history, future):
        frame["day"] = frame.ds.dt.day_of_week
    schema, features = history.attrs["forecast_inputs"]
    assert schema.known == ()
    history.attrs["forecast_inputs"] = (
        dataclasses.replace(schema, known=("day",)),
        features,
    )
    expected = model(history, future, freq="D")
    pd.testing.assert_frame_equal(actual, expected)
