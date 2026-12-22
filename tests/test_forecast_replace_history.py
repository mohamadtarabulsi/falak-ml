# SPDX-License-Identifier: SUL-1.0
"""Verify that corrected observations rebuild state without refitting."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast


def _sales(start=0, stop=30):
    parts = []
    for i, key in enumerate(("east", "west")):
        period = np.arange(max(start, i * 3), stop)
        dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(period, unit="D")
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": dates,
                    "y": 20 + i * 4 + np.sin(period / 3) + period / 5,
                    "stock": period + i,
                    "size": 3 + i,
                    "region": key,
                    "event": period % 3,
                    "known_at": dates - pd.Timedelta(5, "D"),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _fit(recipe, **kwargs):
    return forecast.fit_regression(
        _sales(),
        recipe,
        horizon=3,
        static=["size"],
        categorical=["region"],
        past=kwargs.pop("past", ()),
        fitted=True,
        **kwargs,
    )


@pytest.mark.parametrize("strategy", ["recursive", "stacked", "direct"])
@pytest.mark.parametrize("transformed", [False, True])
def test_corrected_suffix_and_reload(strategy, transformed, tmp_path):
    """Recover the forecast that would follow a clean sequence of updates."""
    recipe = forecast.lag_regression(
        lags=(1, 2),
        rolling=(3,),
        expanding=True,
        ewm=0.4,
        strategy=strategy,
        scale=True,
    )
    if transformed:
        recipe = forecast.transform(
            recipe, differences=(1, 3), scale="robust", log1p=True
        )
    source = _fit(
        recipe,
        keep_last_n=2,
        known=("event",),
        past=() if strategy == "recursive" else ("stock",),
    )
    expected = _fit(
        recipe,
        keep_last_n=2,
        known=("event",),
        past=() if strategy == "recursive" else ("stock",),
    )
    expected.update(_sales(30, 33))
    source.update(_sales(30, 33).assign(y=37.0, stock=1))
    plan = _sales(33, 36).drop(columns="y")
    before = source.predict(future=plan)
    actual = source.replace_history(_sales(stop=33).iloc[::-1])
    pd.testing.assert_frame_equal(
        actual.predict(future=plan), expected.predict(future=plan)
    )
    assert actual.training_rows == expected.training_rows
    assert actual.retained_history == 2
    assert not source.fitted_values().empty
    with pytest.raises(ValueError, match="fitted=True"):
        actual.fitted_values()
    path = tmp_path / "corrected.falak"
    forecast.save_regression(actual, path)
    loaded = forecast.load_regression(path)
    for fitted in (actual, expected, loaded):
        fitted.update(_sales(33, 35))
    next_plan = _sales(35, 38).drop(columns="y")
    for fitted in (actual, loaded):
        pd.testing.assert_frame_equal(
            fitted.predict(future=next_plan), expected.predict(future=next_plan)
        )
    pd.testing.assert_frame_equal(source.predict(future=plan), before)


@pytest.mark.parametrize(
    "changed, match",
    [
        (_sales(stop=29), "calendar"),
        (_sales().assign(size=1), "Static"),
        (_sales().assign(region="east"), "Static"),
        (_sales().query("unique_id == 'west'"), "IDs"),
        (_sales(29), "at least"),
        (_sales().assign(available_at=pd.Timestamp("2024-01-31")), "origin"),
    ],
)
def test_invalid_replacement(changed, match):
    """Check present IDs, calendar, fixed fields and the release cutoff."""
    fitted = _fit(forecast.regression())
    before = fitted.predict()
    with pytest.raises(ValueError, match=match):
        fitted.replace_history(changed)
    pd.testing.assert_frame_equal(fitted.predict(), before)


def test_changed_calendar_and_subset():
    """Keep the original grid even with frequencies spanning several days."""
    data = _sales()
    data["ds"] += data["ds"] - data["ds"].min()
    fitted = forecast.fit_regression(data, freq="2D").subset(["west"])
    rows = data.query("unique_id == 'west'")
    with pytest.raises(ValueError, match="calendar"):
        fitted.replace_history(
            rows.assign(ds=rows["ds"] + pd.Timedelta(1, "D"))
        )
    pd.testing.assert_frame_equal(
        fitted.predict(), fitted.replace_history(rows).predict()
    )


def test_differencing_requires_enough_data():
    """Fail before rebuilding lags when there are too few anchor values."""
    recipe = forecast.transform(forecast.regression(), differences=(2, 4))
    fitted = _fit(recipe)
    with pytest.raises(ValueError, match="differencing"):
        fitted.replace_history(_sales(24))
    with pytest.raises(ValueError, match="IDs"):
        fitted.replace_history(_sales().query("unique_id == 'east'"))


def _ticks(pl, start=0, stop=30):
    return (
        pl.from_pandas(_sales(start, stop))
        .with_columns(
            ds=(
                pl.col("ds") - pl.lit(pd.Timestamp("2024-01-01"))
            ).dt.total_days()
        )
        .drop("known_at")
    )


@pytest.mark.parametrize("frozen", [True, False])
def test_polars_correction_and_reload(frozen, tmp_path):
    """Keep training normalization frozen when requested, rebuild otherwise."""
    pl = pytest.importorskip("polars")
    source = forecast.fit_polars(
        _ticks(pl),
        {"ridge": Ridge()},
        horizon=2,
        freq=1,
        scale=True,
        freeze_scale=frozen,
        lags=(1, 2),
        differences=(1,),
        past=["stock"],
        static=["size"],
    )
    checkpoint = source.checkpoint()
    source.update(_ticks(pl, 30, 32).with_columns(y=50))
    before = source.predict()
    actual = source.replace_history(_ticks(pl, stop=32).lazy())
    assert source.predict().equals(before)
    if frozen:
        assert actual.frozen_scale.equals(source.frozen_scale)
    path = tmp_path / "corrected.falak"
    actual.save(path)
    loaded = forecast.load_polars(path)
    source.resume(checkpoint).update(_ticks(pl, 30, 32))
    for fitted in (actual, loaded, source):
        fitted.update(_ticks(pl, 32, 33))
    for fitted in (actual, loaded):
        assert fitted.predict().equals(source.predict())


def test_polars_constraints():
    """Reject unreleased labels even if the current lags do not use them."""
    pl = pytest.importorskip("polars")
    data = _ticks(pl)
    fitted = forecast.fit_polars(
        data, {"ridge": Ridge()}, horizon=2, freq=1, lags=(3,), static=["size"]
    )
    for wrong, match in [
        (data.filter(pl.col("unique_id") == "west"), "IDs"),
        (data.with_columns(size=15), "static"),
        (data.with_columns(available_at=30), "released"),
        (data.with_columns(ds=pl.col("ds") - 1), "calendar"),
    ]:
        with pytest.raises(ValueError, match=match):
            fitted.replace_history(wrong)
