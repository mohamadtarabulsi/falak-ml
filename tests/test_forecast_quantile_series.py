# SPDX-License-Identifier: SUL-1.0
"""Checks quantile fits on gaps, ended and short series, and integer steps."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_KEYS = ["unique_id", "ds"]
_LEVELS = (0.1, 0.5, 0.9)


def _series(name, count, level=50.0, end="2025-04-10", seed=0):
    """Draws a weekly cycle with noise that ends on a date."""
    days = pd.date_range(end=end, periods=count)
    noise = np.random.default_rng(seed).normal(scale=level / 25, size=count)
    cycle = level * (1 + 0.2 * np.sin(2 * np.pi * days.day_of_week / 7))
    return pd.DataFrame({"unique_id": name, "ds": days, "y": cycle + noise})


def _panel(count=80):
    return pd.concat(
        [_series("a", count), _series("b", count, 200.0, seed=1)],
        ignore_index=True,
    )


def _models():
    return {
        "naive": forecast.baseline_quantiles("naive", quantiles=_LEVELS),
        "cycle": forecast.baseline_quantiles(
            "seasonal_naive", period=7, quantiles=_LEVELS
        ),
    }


def _points():
    return {"last": forecast.seasonal(1), "week": forecast.seasonal(7)}


def _fit(data, *, horizon=3, freq="D", windows=3, options=None, **kwargs):
    kwargs.setdefault("models", _models())
    predictor = forecast.Predictor(horizon, freq=freq, **(options or {}))
    return predictor.fit_quantiles(data, windows=windows, step=7, **kwargs)


def _recorder(seen):
    """Repeats the last value and records each training panel."""

    def model(history, future, *, freq):
        del freq
        seen.append(history[[*_KEYS, "y"]].copy())
        last = future["unique_id"].map(history.groupby("unique_id")["y"].last())
        return pd.concat(
            [
                future[_KEYS].assign(quantile=q, prediction=last * (0.5 + q))
                for q in _LEVELS
            ]
        )

    return model


def test_complete_data_gives_the_same_result_with_every_option():
    options = {"max_gap": 2, "min_history": 20, "keep_ended": True}
    plain = _fit(_panel(), point_models=_points(), calibration_windows=8)
    guarded = _fit(
        _panel(), point_models=_points(), calibration_windows=8, options=options
    )
    assert plain.selected_model == guarded.selected_model
    for name in ("leaderboard", "validation", "future", "fits"):
        pd.testing.assert_frame_equal(
            getattr(plain, name), getattr(guarded, name)
        )


def test_gaps_are_filled_for_training_and_never_scored():
    data = _panel()
    last = data["ds"].max()
    # One gap is inside the last window, one in the training rows.
    gone = [last - pd.Timedelta(1, "D"), last - pd.Timedelta(40, "D")]
    broken = data[~(data["ds"].isin(gone) & (data["unique_id"] == "a"))]
    with pytest.raises(ValueError, match="No row for 2025-03-01"):
        _fit(broken)
    result = _fit(
        broken,
        options={"max_gap": 1},
        point_models=_points(),
        calibration_windows=8,
    )
    rows = result.validation_predictions()
    keys = pd.MultiIndex.from_frame(rows[_KEYS])
    assert keys.isin([("b", gone[0])]).any()
    assert not keys.isin([("a", gone[0])]).any()
    assert set(rows["model"]) == {*result.model_names}
    assert "quantile_ensemble" in result.model_names
    # Three windows of three days for two series, less the missing outcome.
    assert (result.leaderboard["n"] == 3 * 3 * 2 - 1).all()
    actual = rows.merge(broken, on=_KEYS, validate="m:1")
    assert len(actual) == len(rows)
    np.testing.assert_array_equal(actual["actual"], actual["y"])
    assert set(result.future["unique_id"]) == {"a", "b"}
    # The rule applies again to later data.
    pd.testing.assert_frame_equal(
        result.predict_quantiles(broken), result.predict_quantiles()
    )
    with pytest.raises(ValueError, match="more than max_gap=1"):
        _fit(
            data[~data["ds"].isin([gone[1], gone[1] + pd.Timedelta(1, "D")])],
            options={"max_gap": 1},
        )


def test_a_window_without_outcomes_is_left_out():
    data = _series("a", 120)
    last = data["ds"].max()
    broken = data[data["ds"] != last - pd.Timedelta(7, "D")]
    result = _fit(
        broken,
        horizon=1,
        windows=3,
        options={"max_gap": 1},
        models={},
        point_models=_points(),
        calibration_windows=10,
    )
    assert result.validation["origin"].nunique() == 2


def test_known_inputs_reach_the_future_across_a_gap():
    data = _panel().assign(price=lambda rows: rows["ds"].dt.day % 5 + 1.0)
    later = data.groupby("unique_id").tail(3).assign(y=np.nan)
    later["ds"] += pd.Timedelta(3, "D")
    data = pd.concat([data, later], ignore_index=True)
    data["known_at"] = data["ds"] - pd.Timedelta(30, "D")
    middle = (data["unique_id"] == "b") & (data["ds"] == "2025-03-20")
    data.loc[middle, "y"] = np.nan
    models = {
        "boosted": forecast.quantile_regression(
            _LEVELS, strategy="direct", lags=(1, 7)
        )
    }
    result = _fit(
        data, models=models, options={"max_gap": 1, "known": ("price",)}
    )
    assert result.future["ds"].min() == pd.Timestamp("2025-04-11")
    changed = data.copy()
    changed.loc[changed["ds"] > "2025-04-10", "price"] += 1
    assert result.predict_quantiles(changed)["ds"].nunique() == 3


def test_ended_series_count_in_the_windows_they_reached():
    ended = _series("old", 80, 90.0, end="2025-04-01", seed=2)
    data = pd.concat([_panel(), ended], ignore_index=True)
    with pytest.raises(ValueError, match="keep_ended=True"):
        _fit(data)
    seen = []
    result = _fit(
        data,
        models={"last": _recorder(seen)},
        options={"keep_ended": True},
    )
    # Windows start on 25 March, 1 April and 8 April. The series ended on
    # 1 April, so only the first one has all three outcomes.
    rows = result.validation_predictions(models=["last"])
    old = rows.loc[rows["unique_id"] == "old"]
    assert old["origin"].unique().tolist() == [pd.Timestamp("2025-03-25")]
    assert len(old) == 3 * len(_LEVELS)
    present = ["old" in set(rows["unique_id"]) for rows in seen]
    assert present == [True, False, False, False]
    assert seen[0].groupby("unique_id")["ds"].max().nunique() == 1
    assert "old" not in set(result.future["unique_id"])
    again = result.predict_quantiles(data)
    assert set(again["unique_id"]) == {"a", "b"}


def test_ended_series_join_blends_and_calibrated_points():
    ended = _series("old", 80, 90.0, end="2025-04-01", seed=2)
    young = _series("new", 20, 90.0, end="2025-04-01", seed=3)
    data = pd.concat([_panel(), ended, young], ignore_index=True)
    result = _fit(
        data,
        options={"keep_ended": True},
        point_models=_points(),
        calibration_windows=8,
    )
    rows = result.validation_predictions()
    counts = rows.groupby(["model", "unique_id"]).size().unstack()
    assert (counts["old"] == 3 * len(_LEVELS)).all()
    assert "quantile_ensemble" in counts.index
    # Every running series has more history before the first window.
    assert "new" not in counts


def test_short_series_follow_the_predictor_and_get_a_range():
    data = pd.concat(
        [_panel(), _series("new", 9, 500.0, seed=4), _series("one", 1, 10.0)],
        ignore_index=True,
    )
    options = {"min_history": 30}
    result = _fit(data, options=options)
    plain = _fit(_panel())
    pd.testing.assert_frame_equal(result.leaderboard, plain.leaderboard)
    issued = result.predict_quantiles(models=result.model_names)
    assert set(issued["model"]) == set(result.model_names)
    assert issued.groupby("model")["unique_id"].nunique().eq(4).all()
    assert not issued.isna().any().any()
    # The median is the baseline that Predictor.fit uses.
    points = forecast.Predictor(3, min_history=30)
    points.fit(data, {"hourly": forecast.seasonal(50)}, windows=1)
    expected = points.predict().query("unique_id in ['new', 'one']")
    median = result.predict().query("unique_id in ['new', 'one']")
    np.testing.assert_allclose(median["prediction"], expected["prediction"])
    later = pd.concat([data, _next(data)], ignore_index=True)
    fresh = result.predict_quantiles(later)
    assert fresh["origin"].unique() == [pd.Timestamp("2025-04-12")]
    assert fresh["unique_id"].nunique() == 4
    assert (
        result.compact().predict_quantiles().equals(result.predict_quantiles())
    )
    outcomes = pd.concat(
        [_next(data, days) for days in (1, 2, 3)], ignore_index=True
    )
    scored = result.predictions(outcomes, models=["naive"])
    assert len(scored) == 4 * 3 * len(_LEVELS)


def _next(data, days=1):
    """Repeats the last row of each series on a later date."""
    last = data.sort_values("ds").groupby("unique_id").tail(1)
    return last.assign(ds=last["ds"] + pd.Timedelta(days, "D"))


def test_the_range_of_short_series_covers_new_outcomes():
    # Every series follows a random walk with steps of 2% of its level.
    rng = np.random.default_rng(5)
    days = pd.date_range("2025-01-01", periods=123)
    parts, truth = [], []
    for index in range(300):
        level = 10.0 ** rng.uniform(0, 3)
        size = 123 if index < 40 else 8
        values = level * (1 + 0.02 * rng.normal(size=size).cumsum())
        rows = pd.DataFrame(
            {"unique_id": f"s{index:03}", "ds": days[-size:], "y": values}
        )
        parts.append(rows[:-3])
        if size == 8:
            truth.append(rows[-3:])
    config = forecast.Predictor(3, min_history=30, freq="D")
    result = config.fit_quantiles(
        pd.concat(parts), {"naive": _models()["naive"]}, windows=2
    )
    wide = result.future.pivot(
        index=_KEYS, columns="quantile", values="prediction"
    )
    outcome = pd.concat(truth).set_index(_KEYS)["y"]
    wide = wide.loc[outcome.index]
    inside = outcome.between(wide[0.1], wide[0.9]).groupby(level=1).mean()
    assert inside.between(0.74, 0.86).all(), inside
    width = (wide[0.9] - wide[0.1]).groupby(level=1).mean()
    assert width.is_monotonic_increasing


def test_integer_steps_match_the_same_fit_on_dates():
    data = _panel()
    steps = data.assign(ds=(data["ds"] - data["ds"].min()).dt.days * 2 + 5)
    dated = _fit(data, freq="D", models=_models())
    result = _fit(steps, freq=2, models=_models())
    assert result.future["ds"].unique().tolist() == [165, 167, 169]
    assert result.future["origin"].unique().tolist() == [165]
    np.testing.assert_allclose(
        result.leaderboard["pinball"], dated.leaderboard["pinball"]
    )
    past = result.validation_predictions()
    assert pd.api.types.is_integer_dtype(past["ds"])
    assert past["origin"].max() == 159
    assert result.validation["ds"].equals(past["ds"])
    pd.testing.assert_frame_equal(result.predict_quantiles(), result.future)
    more = pd.concat([steps, _step(steps, 165)], ignore_index=True)
    assert result.predict(more)["ds"].min() == 167
    fresh = result.refresh(more)
    assert fresh.future["origin"].unique().tolist() == [167]
    assert fresh.predict()["ds"].tolist()[:3] == [167, 169, 171]
    outcomes = pd.concat([_step(steps, label) for label in (165, 167, 169)])
    scores = result.evaluate(outcomes, as_of=172)
    assert len(scores) == len(result.model_names)
    with pytest.raises(ValueError, match="before the selection cutoff"):
        result.predict(steps[steps["ds"] < 140])
    with pytest.raises(ValueError, match="No row for 25. List"):
        _fit(steps[steps["ds"] != 25], freq=2)


def _step(steps, label):
    last = steps.sort_values("ds").groupby("unique_id").tail(1)
    return last.assign(ds=label)


def test_the_rules_work_together_and_survive_saving(tmp_path):
    data = pd.concat(
        [
            _panel(),
            _series("old", 80, 90.0, end="2025-04-01", seed=2),
            _series("new", 9, 500.0, seed=4),
        ],
        ignore_index=True,
    )
    data["ds"] = (data["ds"] - data["ds"].min()).dt.days
    hole = (data["unique_id"] == "a") & (data["ds"] == 50)
    options = {"max_gap": 2, "min_history": 30, "keep_ended": True}
    result = _fit(data[~hole], freq=1, options=options)
    assert result.future["unique_id"].unique().tolist() == ["a", "b", "new"]
    assert "old" in set(result.validation["unique_id"])
    path = tmp_path / "result.falak"
    with pytest.raises(ValueError, match="Archives need dates"):
        result.save(path, data_only=True)
    result.save(path)
    loaded = forecast.AutoQuantiles.load(path, trusted=True)
    pd.testing.assert_frame_equal(
        loaded.predict_quantiles(data[~hole]), result.predict_quantiles()
    )
    with pytest.raises(ValueError, match="Use refresh instead"):
        result.advance(data[~hole])
    kept = result.refresh(data[~hole])
    pd.testing.assert_frame_equal(kept.leaderboard, result.leaderboard)


def test_windows_need_enough_history():
    ended = _series("old", 80, 90.0, end="2025-04-01", seed=2)
    data = pd.concat([_panel(20), ended], ignore_index=True)
    with pytest.raises(ValueError, match="Not enough history"):
        _fit(data, windows=4, options={"keep_ended": True})
