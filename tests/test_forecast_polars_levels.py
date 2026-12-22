# SPDX-License-Identifier: SUL-1.0
"""Calibrate several interval targets from the same Polars predictions."""

import numpy as np
import pytest

from falak_ml import forecast

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _rows():
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": tick,
                "y": (tick % 5 + tick // 3) * multiplier,
                "available_at": tick + tick % 2,
            }
            for name, multiplier in [("a", 1.0), ("b", 9.0)]
            for tick in range(56)
        ]
    )


def _compare(rows, target, expected):
    matching = rows.filter(level=target).drop("level")
    testing.assert_frame_equal(matching, expected)


@pytest.mark.parametrize("signed", [False, True])
def test_rolling_levels(signed):
    """Keep one score per model and level, even with delayed releases."""
    options = dict(
        horizon=[1, 3],
        freq=1,
        lags=[2, 3],
        windows=7,
        refit=False,
        calibration_window=4,
        asymmetric=signed,
    )
    data = _rows()
    levels = [0.8, 0.4, 0.6]
    run = forecast.polars_run(data.lazy(), levels=levels, **options)
    cv = forecast.polars_cv(data, levels=levels, **options)
    testing.assert_frame_equal(run.backtest, cv)
    assert cv["level"].to_list() == levels * (cv.height // len(levels))
    assert run.leaderboard.height == len(levels)
    for target in levels:
        single = forecast.polars_run(data, level=target, **options)
        _compare(cv, target, single.backtest)
        _compare(run.future, target, single.future)
        _compare(run.leaderboard, target, single.leaderboard)


@pytest.mark.parametrize("signed", [False, True])
def test_deployed_levels(signed, monkeypatch):
    """One deployment pass handles decimal rank boundaries and missing leads."""
    model = forecast.calibrate_polars(
        _rows().drop("available_at"),
        freq=1,
        horizon=[1, 3],
        strategy="recursive",
        windows=8,
        calibration_window=4,
        asymmetric=signed,
        level=0.6,
    )
    horizon = [1, 3, 7]
    original = forecast.PolarsFitted.predict
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(kwargs["horizon"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(forecast.PolarsFitted, "predict", counted)
    levels = np.array([0.8, 0.6], dtype=np.float32)
    bands = model.predict(levels=levels, horizon=horizon)
    assert calls == [horizon]
    assert bands["level"].to_list() == [0.8, 0.6] * 6
    assert bands.filter(horizon=7)["lower"].null_count() == 4
    supported = bands.filter(horizon=1, level=0.6)
    assert supported["n_calibration"].to_list() == [4, 4]
    assert supported["lower"].null_count() == 0
    if signed:
        assert bands.filter(level=0.8)["upper"].null_count() == 6
    _compare(bands, 0.6, model.predict(horizon=horizon))
    _compare(bands, 0.8, model.predict(horizon=horizon, level=0.8))


def test_no_calibration_history():
    """Missing outcomes retain all requested levels and null limits."""
    data = _rows().with_columns(
        available_at=pl.when(pl.col("ds") >= 50)
        .then(56)
        .otherwise(pl.col("ds"))
    )
    model = forecast.calibrate_polars(
        data, freq=1, horizon=2, windows=3, lags=[8]
    )
    bands = model.predict(levels=[0.8, 0.5])
    assert bands["n_calibration"].to_list() == [0] * 8
    assert bands["lower"].null_count() == bands["upper"].null_count() == 8


def test_categorical_levels():
    """Retain fold diagnostics only once for all coverage levels."""
    data = _rows().with_columns(region=pl.col("unique_id"))
    options = dict(
        freq=1,
        lags=[2, 3],
        categorical=["region"],
        static=["region"],
        horizon=1,
        windows=5,
        fitted=True,
        include_reference=True,
    )
    result = forecast.categorical_polars_cv(data, levels=[0.5, 0.6], **options)
    single = forecast.categorical_polars_cv(data, level=0.5, **options)
    _compare(result.predictions, 0.5, single.predictions)
    testing.assert_frame_equal(result.fitted, single.fitted)


@pytest.mark.parametrize(
    "settings",
    [
        {"level": 0.9, "levels": [0.5]},
        {"levels": []},
        {"levels": [0.6, np.float32(0.6)]},
        {"levels": [np.nan]},
        {"levels": [0.9], "calibration_window": 0},
    ],
)
def test_reject_ambiguous_levels(settings):
    """Validate coverage before trying to train."""
    with pytest.raises(ValueError, match="levels|calibration_window"):
        forecast.polars_cv(_rows(), freq=1, horizon=1, windows=2, **settings)
