# SPDX-License-Identifier: SUL-1.0
"""Checks complete rolling predictions and selection as information arrives."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data(count=50):
    dates = pd.date_range("2024-01-01", periods=count)
    return pd.DataFrame({"ds": dates, "y": np.arange(count, dtype=float)})


def _fixed(value):
    def constant(history, future, *, freq):
        assert not history.empty and freq
        return future.assign(prediction=value)

    return constant


def test_default_run_matches_independent_paths():
    """Historical evaluation and live fitting agree with standalone APIs."""
    data = _data()
    result = forecast.run(data, horizon=2, windows=3, level=0.5)
    backtest = forecast.backtest(
        data, horizon=2, windows=3, level=0.5, ensemble=True, select=True
    )
    pd.testing.assert_frame_equal(result.backtest, backtest)
    assert result.leaderboard.mae.is_monotonic_increasing
    assert (result.leaderboard.n == 6).all()
    assert (result.future.n_calibration == 3).all()
    assert "actual" not in result.future and "available_at" not in result.future
    live = forecast.predict(data, horizon=2)
    regular = result.future[result.future.model.isin(live.model)]
    pd.testing.assert_frame_equal(live, regular[live.columns])
    assert set(result.future.model) == {
        "ridge",
        "forest",
        "seasonal",
        "auto",
        "ensemble",
    }


def test_gap_beyond_cycle_and_max_history():
    data = _data(10)
    data["available_at"] = data.ds + pd.offsets.Day(4)
    result = forecast.predict(
        data, {"week": forecast.seasonal(3)}, horizon=5, max_history=3
    )
    assert result.prediction.tolist() == [4, 5, 3, 4, 5]
    assert result.train_end.eq(data.ds[5]).all()
    assert result.n_train.eq(3).all()
    assert result.bridge.eq(4).all()
    assert result.horizon.tolist() == [1, 2, 3, 4, 5]


def test_rolling_lead_and_id_specific_selection():
    data = pd.concat(
        [_data().assign(unique_id="up"), _data().assign(unique_id="down")]
    )
    data.loc[data.unique_id == "down", "y"] = 0
    result = forecast.run(
        data,
        {"low": _fixed(0), "high": _fixed(50)},
        horizon=3,
        windows=4,
        step=1,
        ensemble=False,
    )
    auto = result.backtest.query("model == 'auto'")
    assert auto.query("unique_id == 'down'").selected_model.eq("low").all()
    up = auto.query("unique_id == 'up'")
    assert up.selected_model.tolist() == [
        "low",
        "low",
        "low",
        "high",
        "low",
        "low",
        "high",
        "high",
        "low",
        "high",
        "high",
        "high",
    ]
    assert result.future.query("model == 'auto'").selected_model.tolist() == [
        "low",
        "low",
        "low",
        "high",
        "high",
        "high",
    ]


def test_unreleased_tail_cannot_change_live_decision_or_bounds():
    data = _data()
    data["available_at"] = data.ds + pd.offsets.Day(1)
    data.loc[44:, "available_at"] = data.ds[49] + pd.offsets.Day(1)
    models = {"first": _fixed(-10), "second": forecast.seasonal(2)}
    result = forecast.run(data, models, horizon=1, windows=20)
    poisoned = data.copy()
    poisoned.loc[44:, "y"] = -9999999
    changed = forecast.run(poisoned, models, horizon=1, windows=20)
    pd.testing.assert_frame_equal(result.future, changed.future)
    assert result.future.n_calibration.eq(14).all()
    assert result.future.bridge.eq(6).all()
    assert result.future.selected_model.dropna().item() == "second"
    assert not result.leaderboard.equals(changed.leaderboard)


def test_equal_weight_is_chosen_and_intervals_are_historical():
    data = _data().assign(y=5)
    result = forecast.run(
        data,
        {"low": _fixed(0), "high": _fixed(10)},
        horizon=1,
        windows=12,
        level=0.5,
        calibration_window=2,
    )
    auto = result.backtest.query("model == 'auto'")
    assert auto.selected_model.tolist() == ["low"] + ["ensemble"] * 11
    assert np.isnan(auto.lower.iloc[0])
    assert auto.lower.iloc[1] == 0
    assert auto.lower.iloc[3] == 5
    assert result.future.n_calibration.eq(2).all()


def test_out_of_order_releases_match_naive_selection():
    rng = np.random.default_rng(777)
    data = _data(100)
    data["y"] = rng.normal(size=len(data))
    data["available_at"] = data.ds + pd.to_timedelta(
        rng.integers(0, 12, len(data)), unit="D"
    )
    result = forecast.run(
        data,
        {"left": _fixed(-1), "right": _fixed(1)},
        horizon=4,
        windows=30,
        step=2,
        ensemble=False,
    )
    for row in result.backtest.query("model == 'auto'").itertuples():
        past = result.backtest
        eligible = past[
            (past.horizon == row.horizon)
            & (past.available_at < row.origin)
            & (past.model == "left")
        ]
        left = (eligible.actual + 1).abs().sum()
        right = (eligible.actual - 1).abs().sum()
        assert row.selected_model == ("left" if left <= right else "right")


def test_forecasters_get_only_their_own_copies_and_results_align():
    def mutate(history, future, *, freq):
        assert freq == "D"
        assert "y" not in future and "available_at" not in history
        assert "ignored" not in future and "ignored" not in history
        assert history.ds.max() < future.ds.min()
        history["y"] = -100
        future["prediction"] = future.ds.dt.day
        output = future.iloc[::-1].copy()
        future["ds"] = pd.NaT
        return output

    data = _data(14).assign(ignored=7)
    result = forecast.backtest(
        data,
        {"days": mutate, "last": forecast.seasonal(1)},
        horizon=3,
        windows=2,
        level=None,
    )
    assert result.prediction.tolist() == [
        9,
        10,
        11,
        12,
        13,
        14,
        7,
        7,
        7,
        10,
        10,
        10,
    ]
    assert "lower" not in result
    assert data.y.iloc[0] == 0


def test_covariates_and_future_suffix():
    data = _data(40)
    data["holiday"] = np.arange(40) % 2
    data["known_at"] = pd.Timestamp("2023-12-01")
    data.loc[37:, "y"] = np.nan

    def holiday(history, future, *, freq):
        assert freq == "D"
        assert "holiday" in history and "known_at" not in history
        return future.assign(prediction=future.holiday * 4)

    result = forecast.run(
        data,
        {"holiday": holiday},
        horizon=3,
        windows=5,
        known=["holiday"],
        select=False,
        ensemble=False,
    )
    assert result.future.prediction.tolist() == [4, 0, 4]
    assert len(result.backtest) == 15
    data.loc[39, "known_at"] = data.ds[37]
    with pytest.raises(ValueError, match="known|available"):
        forecast.predict(
            data, {"holiday": holiday}, horizon=3, known=["holiday"]
        )


@pytest.mark.parametrize(
    "bad",
    [
        lambda frame: None,
        lambda frame: frame.iloc[:1],
        lambda frame: pd.concat([frame.iloc[:1], frame.iloc[:1]]),
        lambda frame: frame.drop(columns="ds"),
        lambda frame: frame.assign(ds=frame.ds.dt.date),
        lambda frame: frame.assign(ds=frame.ds + pd.offsets.Day(1)),
        lambda frame: frame.assign(unique_id="stranger"),
        lambda frame: frame.assign(prediction=True),
        lambda frame: frame.assign(prediction=2**53 + 1),
        lambda frame: frame.assign(
            prediction=np.array([2**53 + 1, 1], dtype=object)
        ),
        lambda frame: frame.assign(prediction=np.inf),
        lambda frame: frame.assign(prediction=["one", "two"]),
        lambda frame: frame.assign(prediction=np.nan),
        lambda frame: frame.assign(prediction=[2j, 3j]),
    ],
)
def test_malformed_forecasts_rejected(bad):
    def broken(history, future, *, freq):
        assert freq == "D" and not history.empty
        return bad(future.assign(prediction=1))

    with pytest.raises(ValueError, match="prediction") as failure:
        forecast.predict(_data(), {"broken": broken}, horizon=2)
    assert "broken" in failure.value.__notes__[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"models": {}},
        {"models": [1]},
        {"models": {"no": 1}},
        {"models": {"": _fixed(1)}},
        {"models": {" a": _fixed(1)}},
        {"models": {"a\nb": _fixed(1)}},
        {"models": {1: _fixed(1)}},
        {"models": {"auto": _fixed(1)}},
        {"models": {"ensemble": _fixed(1)}},
        {"select": 1},
        {"ensemble": "no"},
        {"windows": 0},
        {"horizon": False},
        {"windows": 99},
        {"step": -1},
        {"level": None, "calibration_window": 1},
    ],
)
def test_invalid_plan(kwargs):
    options = {"horizon": 2, "windows": 3, **kwargs}
    with pytest.raises(ValueError):
        forecast.run(_data(), **options)


def test_insufficient_history_and_overflow():
    with pytest.raises(ValueError, match="seasonal"):
        forecast.predict(_data(3), {"week": forecast.seasonal()}, horizon=1)
    with pytest.raises(ValueError, match="period"):
        forecast.defaults(False)
    with pytest.raises(ValueError, match="numeric range"):
        forecast.run(
            _data(),
            {"one": _fixed(1e308), "two": _fixed(1e308)},
            horizon=1,
            windows=1,
        )


def test_seasonal_rejects_missing_series_and_frequency():
    repeat = forecast.seasonal()
    history = _data().assign(unique_id="one")
    future = _data(1).assign(unique_id="two").drop(columns="y")
    with pytest.raises(ValueError, match="Missing seasonal history"):
        repeat(history, future, freq="D")
    with pytest.raises(ValueError, match="freq"):
        repeat(history, future, freq="")
