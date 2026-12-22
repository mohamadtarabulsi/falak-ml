# SPDX-License-Identifier: SUL-1.0
"""Check that the presets for ranges learn from short and late histories."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _pretrained_presets
from falak_ml.forecast import _quantile_schedule

# pylint: disable=protected-access


@pytest.fixture(autouse=True)
def _no_download(monkeypatch):
    """Keeps the best preset to the models that need no weights."""
    monkeypatch.setattr(_pretrained_presets, "available", lambda: False)


def _panel(days, series=3, seed=0, late=0):
    """Makes daily random walks whose values arrive up to late days later."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-03-01", periods=days, freq="D")
    frames = []
    for number in range(series):
        frame = pd.DataFrame(
            {
                "unique_id": f"shop {number}",
                "ds": dates,
                "y": 50 + rng.normal(size=days).cumsum(),
            }
        )
        if late:
            waits = rng.integers(0, late + 1, days)
            frame["available_at"] = dates + pd.to_timedelta(waits, unit="D")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _fit(data, horizon, preset, **options):
    plan = forecast.Predictor(horizon, freq="D")
    return plan.fit_quantiles(
        data, preset=preset, quantiles=(0.1, 0.5, 0.9), **options
    )


def _width(model):
    """Returns the oldest input of a boosted recipe or a forest."""
    models = getattr(model, "models", None) or (model.model,)
    return max(one.spec.width for one in models)


@pytest.mark.parametrize(
    ("preset", "oldest"),
    [
        ("best", {"direct": 6}),
        ("boosted", {"direct": 6, "stacked": 6}),
        ("forest", {"forest_quantiles": 6, "forest_samples": 7}),
        ("all", {"direct": 6, "stacked": 6, "recursive": 7}),
    ],
)
def test_presets_shorten_their_lags_to_fit(preset, oldest):
    # Before the only past date there are 18 rows, and 12 of them are leads.
    result = _fit(_panel(30), 12, preset, windows=1)
    models = result._models
    assert set(oldest) <= set(models)
    for name, width in oldest.items():
        assert _width(models[name]) <= width
        assert set(result.predict_quantiles()["quantile"]) == {0.1, 0.5, 0.9}


def test_a_long_history_keeps_every_input():
    models = _fit(_panel(60), 3, "all", windows=1)._models
    for name in ("direct", "stacked", "recursive", "forest_samples"):
        members = getattr(models[name], "models", None) or (models[name].model,)
        for one in members:
            assert one.spec.lags == (1, 2, 7) and one.spec.windows == (7,)


def test_models_without_a_row_to_learn_from_are_left_out():
    result = _fit(_panel(10), 7, "best", windows=1)
    assert set(result.leaderboard["model"]) == {"seasonal_naive"}
    models = _fit(_panel(10), 7, "all", windows=1)._models
    assert set(models) == {"recursive", "forest_samples"}
    with pytest.raises(ValueError, match="too few rows to learn 7 steps"):
        _fit(_panel(10), 7, "boosted", windows=1)


def test_a_history_limit_counts():
    models = _fit(_panel(80), 5, "boosted", windows=1, max_history=9)._models
    assert _width(models["direct"]) == 2


def _slow_room(data, horizon, windows, most):
    """Counts the released rows of each series and date one by one."""
    one_step, multi_step = [], []
    dates = sorted(data["ds"].unique())
    ends = [len(dates) - horizon * (k + 1) for k in range(windows)]
    origins = [dates[end] for end in ends]
    origins.append(dates[-1] + pd.Timedelta(1, "D"))
    for _, rows in data.groupby("unique_id"):
        for origin in origins:
            past = rows[rows["ds"] < origin].iloc[-most:]
            known = 0
            for arrival in past["available_at"]:
                if arrival >= origin:
                    break
                known += 1
            bridge = len(past) - known
            one_step.append(known - 1)
            multi_step.append(known - bridge - horizon)
    return min(one_step), min(multi_step)


@pytest.mark.parametrize("seed", range(6))
def test_late_values_leave_less_room(seed):
    data = _panel(40, seed=seed, late=4)
    horizon, windows = 4, 3
    most = (1_000, 14)[seed % 2]
    room = _quantile_schedule.room(
        data,
        dict(horizon=(1, 4), freq="D", known=(), max_history=most),
        dict(windows=windows, step=None),
    )
    slow = _slow_room(data, horizon, windows, most)
    assert (room.one_step, room.multi_step) == slow


@pytest.mark.parametrize("seed", range(4))
def test_every_preset_learns_from_late_values(seed):
    data = _panel(21, seed=seed, late=3)
    for preset in ("best", "all"):
        result = _fit(data, 4, preset, windows=2)
        assert np.isfinite(result.predict_quantiles()["prediction"]).all()


def test_a_saved_search_keeps_the_shorter_lags(tmp_path):
    result = _fit(_panel(20), 9, "boosted", windows=1)
    result.save(tmp_path / "ranges.zip")
    restored = type(result).load(tmp_path / "ranges.zip")
    assert _width(restored._models["direct"]) == 2
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(), result.predict_quantiles()
    )
