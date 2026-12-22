# SPDX-License-Identifier: SUL-1.0
"""Test the packaged projections with multiple prediction blocks."""

import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import automatic
from falak_ml.forecast.pretrained import _Projection

# pylint: disable=protected-access


def _series(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"ds": pd.date_range("2024", periods=len(values)), "y": values}
    )


@pytest.mark.parametrize("variant", ["weekly", "balanced"])
def test_affine_equivariance(variant: str) -> None:
    """Check scaling and alignment independently of series order."""
    data = np.random.default_rng(25).normal(size=35)
    panel = pd.concat(
        [
            _series(data).assign(unique_id="z"),
            _series(23 - 3 * data).assign(unique_id="a"),
            _series(np.full(35, 3.5)).assign(unique_id="b"),
        ]
    ).sample(frac=1, random_state=0)
    result = forecast.predict(
        panel, {"fixed": forecast.pretrained(variant)}, horizon=17
    )
    predictions = result.pivot(
        index="ds", columns="unique_id", values="prediction"
    )
    assert len(predictions) == 17
    np.testing.assert_allclose(predictions["a"], 23 - 3 * predictions["z"])
    assert (predictions["b"] == 3.5).all()


def test_periodic_signal() -> None:
    """The weekly preset should recover a held-out seven-day cycle."""
    values = np.sin(np.arange(49) * 2 * np.pi / 7)
    result = forecast.predict(
        _series(values[:28]),
        {"cycle": forecast.pretrained("weekly")},
        horizon=21,
    )
    assert np.mean(abs(result.prediction - values[28:])) < 0.12


def test_unavailable_tail() -> None:
    """A data revision released after the cutoff cannot change the forecast."""
    frame = _series(np.arange(32))
    frame["available_at"] = frame.ds
    frame.loc[31, "available_at"] = pd.Timestamp("2025-01-01")
    model = {"fixed": forecast.pretrained()}
    expected = forecast.predict(frame, model, horizon=3)
    frame.loc[31, "y"] = 777777
    pd.testing.assert_frame_equal(
        expected, forecast.predict(frame, model, horizon=3)
    )


@pytest.mark.parametrize("freq", ["h", "30min", "6h", "bh"])
def test_warns_when_steps_are_faster_than_daily(freq: str) -> None:
    dates = pd.date_range("2024-01-01 09:00", periods=60, freq=freq)
    frame = pd.DataFrame({"ds": dates, "y": np.arange(60.0)})
    with pytest.warns(UserWarning, match="faster than daily.*seasonal"):
        forecast.predict(
            frame, {"fixed": forecast.pretrained()}, horizon=2, freq=freq
        )


@pytest.mark.parametrize("freq", ["24h", "D", "B", "W", "MS"])
def test_daily_or_slower_steps_do_not_warn(freq: str) -> None:
    dates = pd.date_range("2024-01-01", periods=60, freq=freq)
    frame = pd.DataFrame({"ds": dates, "y": np.arange(60.0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forecast.predict(
            frame, {"fixed": forecast.pretrained()}, horizon=2, freq=freq
        )


def test_no_automatic_lineup_uses_the_projections() -> None:
    dates = pd.date_range("2024-01-01", periods=200, freq="h")
    history = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    history["available_at"] = dates
    config = forecast.Predictor(2, freq="h")._config
    lineups = [
        automatic._presets(name, 24, True)
        for name in ("fast", "balanced", "comprehensive")
    ]
    lineups += [
        _predictor_presets.recipes(config, history, 2, None, None, name)
        for name in _predictor_presets._NAMES
        if name not in _predictor_presets._BASES
    ]
    models = [model for lineup in lineups for model in lineup.values()]
    assert len(models) > 20
    assert not any(isinstance(model, _Projection) for model in models)


def test_reject_invalid_input() -> None:
    """Reject unknown or path-like names and incomplete contexts."""
    with pytest.raises(ValueError, match="balanced"):
        forecast.pretrained("../weekly")
    with pytest.raises(ValueError, match="28 released"):
        forecast.predict(
            _series(np.arange(27)), {"fixed": forecast.pretrained()}, horizon=2
        )
    with pytest.raises(ValueError, match="frequency"):
        forecast.pretrained()(None, None, freq="")
