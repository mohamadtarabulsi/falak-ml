# SPDX-License-Identifier: SUL-1.0
"""Post-training state limits on native Polars models."""

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

pl = pytest.importorskip("polars")


def _data(start, end, names=("a", "b", "c")):
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": tick,
                "y": float((tick * tick + index * tick) % 13 + tick * 0.2 + 3),
                "store": "east" if index < 2 else "west",
            }
            for tick in range(start, end)
            for index, name in enumerate(names)
        ]
    )


def _compare(left, right):
    np.testing.assert_allclose(
        left.predict()["prediction"], right.predict()["prediction"], rtol=1e-11
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_lossless_state(tmp_path, strategy):
    """Exercise all leads, anchors, restored history and future updates."""
    options = dict(
        freq=1,
        horizon=3,
        lags=(1, 3),
        differences=(1, 2),
        scale=True,
        freeze_scale=True,
        strategy=strategy,
        fitted=True,
    )
    training = _data(0, 60)
    full = forecast.fit_polars(training, **options)
    model = forecast.fit_polars(training, keep_last_n=6, **options)
    assert model.keep_last_n == 6
    assert model.frozen_scale.equals(full.frozen_scale)
    assert model.checkpoint().height == 18
    assert model.fitted_values().equals(
        full.fitted_values().filter(pl.col("ds") >= 54)
    )
    _compare(full, model)
    path = tmp_path / "model.falak"
    model.save(path)
    restored = forecast.load_polars(path)
    assert restored.keep_last_n == 6
    _compare(full, restored)
    for tick in range(60, 63):
        rows = _data(tick, tick + 1)
        full.update(rows)
        model.update(rows)
        restored.update(rows)
        _compare(full, restored)
        _compare(full, model)
        assert restored.checkpoint().height == 18
    resumed = forecast.load_polars(path).resume(model.checkpoint())
    _compare(full, resumed)
    with pytest.raises(ValueError, match="tail"):
        resumed.resume(model.checkpoint().filter(pl.col("ds") > 57))
    _compare(full, resumed)
    _compare(full.subset(["a"]), model.subset(["a"]))
    for method, names in [
        ("transfer", ("d", "e")),
        ("replace_history", ("a", "b", "c")),
    ]:
        rows = _data(0, 70, names)
        moved = getattr(model, method)(rows)
        _compare(getattr(full, method)(rows), moved)
        assert moved.checkpoint().height == len(names) * 6


def test_grouped_history():
    """Retain a complete seasonal window at a group boundary."""
    options = dict(
        freq=1,
        horizon=4,
        lags=(1,),
        groupby=("store",),
        group_lag_transforms={1: [lt.Lag(1), lt.SeasonalRollingMean(2, 3)]},
        log1p=True,
        strategy="recursive",
    )
    training = _data(0, 60)
    design = forecast.preprocess_polars(training, **options)
    full = design.fit()
    model = design.fit(keep_last_n=6)
    _compare(full, model)
    _compare(full.subset(["a", "b"]), model.subset(["a", "b"]))
    model.update(_data(60, 62))
    _compare(full.update(_data(60, 62)), model)
    assert model.checkpoint().height == 18


def test_delayed_release():
    """Only reveal the last observation after its publication tick."""
    rows = _data(0, 60).with_columns(
        available_at=pl.when(pl.col("ds") == 59)
        .then(60)
        .otherwise(pl.col("ds"))
    )
    changed = rows.with_columns(
        y=pl.when(pl.col("ds") == 59).then(100.0).otherwise(pl.col("y"))
    )
    options = dict(freq=1, horizon=1, lags=(2,), log1p=True, keep_last_n=2)
    first = forecast.fit_polars(rows, **options)
    second = forecast.fit_polars(changed, **options)
    _compare(first, second)
    for model in (first, second):
        model.update(_data(60, 61))
    assert not first.predict().equals(second.predict())


def test_late_group_member():
    """Group features cannot borrow data published at issuance."""
    rows = _data(0, 60).with_columns(
        available_at=pl.when(
            (pl.col("ds") == 59) & (pl.col("unique_id") == "a")
        )
        .then(60)
        .otherwise(pl.col("ds"))
    )
    with pytest.raises(ValueError, match="Unreleased"):
        forecast.fit_polars(
            rows,
            freq=1,
            horizon=1,
            lags=(2,),
            groupby=("store",),
            group_lag_transforms={1: [lt.Lag(1)]},
            log1p=True,
            keep_last_n=2,
        )


def test_final_fit_only():
    """A small cache leaves fold evaluation and training evidence untouched."""
    rows = _data(0, 80)
    options = dict(freq=1, horizon=2, windows=3, log1p=True, lags=(1, 4))
    full = forecast.polars_run(rows, **options)
    limited = forecast.polars_run(rows, **options, keep_last_n=4)
    assert full.backtest.equals(limited.backtest)
    _compare(full.fitted, limited.fitted)
    assert limited.fitted.checkpoint().height == 12


@pytest.mark.parametrize(
    "options",
    [
        dict(keep_last_n=True),
        dict(keep_last_n=-1),
        dict(keep_last_n=2**63),
        dict(keep_last_n=1),
        dict(keep_last_n=3, differences=(1, 1)),
        dict(keep_last_n=4, scale=True),
        dict(keep_last_n=4, boxcox=True),
        dict(keep_last_n=4, expanding=True),
        dict(keep_last_n=4, ewm=0.5),
    ],
)
def test_invalid_limits(options):
    """Reject unsafe or malformed limits instead of changing predictors."""
    with pytest.raises(ValueError, match="keep_last_n"):
        forecast.fit_polars(
            _data(0, 50), freq=1, horizon=1, lags=(2,), **options
        )


def test_bounded_fit():
    """An existing history limit can already bound an adaptive transform."""
    model = forecast.fit_polars(
        _data(0, 50),
        freq=1,
        horizon=1,
        max_history=20,
        keep_last_n=20,
        scale=True,
        expanding=True,
    )
    assert model.update(_data(50, 60)).checkpoint().height == 60
