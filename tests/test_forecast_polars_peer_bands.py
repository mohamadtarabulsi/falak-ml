# SPDX-License-Identifier: SUL-1.0
"""Blend intervals that also learn from the errors of the other series."""

from fractions import Fraction
import json

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import polars_archive

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")

_OWN = ("unique_id", "horizon")


def _noise(seed, spreads, size=70):
    """Series around zero that differ only in how much they vary."""
    rng = np.random.default_rng(seed)
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "unique_id": f"s{index:02d}",
                    "ds": range(size),
                    "y": rng.normal(0, 1, size) * spread,
                }
            )
            for index, spread in enumerate(spreads)
        ]
    )


def _run(data, windows, horizon=(1, 2), model=None):
    """Two equal models, so that every blend is the same forecast."""
    model = model or DummyRegressor(strategy="constant", constant=0.0)
    return forecast.polars_run(
        data,
        {"one": model, "two": model},
        freq=1,
        horizon=horizon,
        windows=windows,
        step=2,
        lags=(1,),
        refit=False,
    )


def _quantile(own, others, share):
    """Adds up weights in plain loops until they cover the share."""
    extra = min(len(others), 20) if len(own) >= 3 else 0
    weighted = [(value, Fraction(1)) for value in own]
    if extra:
        weighted += [(value, Fraction(extra, len(others))) for value in others]
    seen = 0
    for value, weight in sorted(weighted):
        seen += weight
        if seen >= share * (len(own) + extra + 1):
            return value
    return None


def _reference(rows, uid, lead, origin, level, signed):
    """The rule in words: usual errors, ratios, then a weighted quantile."""
    past = rows.filter(pl.col("available_at") < origin)
    errors = {}
    for row in past.iter_rows(named=True):
        error = row["y"] - row["prediction"]
        errors.setdefault(row["unique_id"], []).append((row["horizon"], error))
    usual = {
        key: sum(abs(error) for _, error in pairs) / len(pairs)
        for key, pairs in errors.items()
    }
    own, others = [], []
    for key, pairs in errors.items():
        ratios = [error / usual[key] for at, error in pairs if at == lead]
        (own if key == uid else others).extend(ratios)
    level = Fraction(str(level))
    if signed:
        level = (1 + level) / 2
        low = _quantile([-v for v in own], [-v for v in others], level)
    else:
        own, others = ([abs(v) for v in side] for side in (own, others))
        low = _quantile(own, others, level)
    high = _quantile(own, others, level)
    if high is None:
        return None, None
    return -low * usual[uid], high * usual[uid]


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("series", [2, 9])
def test_matches_a_plain_loop(series, signed):
    """Every past and future bound follows the rule, or is missing."""
    data = _noise(series, [1 + index for index in range(series)])
    result = _run(data, 9).blend(levels=(0.5, 0.9), asymmetric=signed)
    backtest = result.backtest
    known = 0
    for row in pl.concat(
        [backtest.select(result.future.columns), result.future]
    ).iter_rows(named=True):
        low, high = _reference(
            backtest.filter(level=0.5),
            row["unique_id"],
            row["horizon"],
            row["origin"],
            row["level"],
            signed,
        )
        if high is None:
            assert row["lower"] is None and row["upper"] is None
            continue
        known += 1
        assert row["lower"] == pytest.approx(low, abs=1e-12)
        assert row["upper"] == pytest.approx(high, abs=1e-12)
    assert known > 20


@pytest.mark.parametrize("signed", [False, True])
def test_one_series_uses_its_own_errors(signed):
    """Without other series the bounds are those of separate groups."""
    run = _run(_noise(0, [1.0]), 14)
    options = {"levels": (0.3, 0.5, 0.8, 0.9), "asymmetric": signed}
    shared, own = run.blend(**options), run.blend(by=_OWN, **options)
    testing.assert_frame_equal(shared.future, own.future)
    testing.assert_frame_equal(shared.backtest, own.backtest)


def test_few_windows_still_cover_later_values():
    """Six windows give 90% bounds that hold about 90% of later values."""
    data = _noise(1, [0.1 * 1.1**index for index in range(60)], size=100)
    run = _run(data.filter(pl.col("ds") < 50), 6)
    shared, own = run.blend(level=0.9), run.blend(by=_OWN, level=0.9)
    assert own.future["upper"].null_count() == own.future.height
    assert shared.future["n_calibration"].unique().to_list() == [6]
    later = data.filter(pl.col("ds") >= 50).join(
        shared.future.select("unique_id", "horizon", "lower", "upper"),
        on="unique_id",
    )
    inside = later["y"].is_between(later["lower"], later["upper"])
    assert 0.87 < inside.mean() < 0.93


def test_sizes_and_exact_series_stay_apart():
    """A larger unit scales its own bounds only. An exact series adds none."""
    data = _noise(2, [1.0] * 6)
    first = _run(data, 6).blend(level=0.8).future
    grams = pl.when(unique_id="s00").then(1000 * pl.col("y")).otherwise("y")
    second = _run(data.with_columns(y=grams), 6).blend(level=0.8).future
    ratio = second["upper"] / first["upper"]
    np.testing.assert_allclose(ratio, [1000.0] * 2 + [1.0] * 10)

    flat = pl.DataFrame({"unique_id": "t", "ds": range(70), "y": [0.0] * 70})
    third = _run(pl.concat([data, flat]), 6).blend(level=0.8).future
    testing.assert_frame_equal(third.head(12), first)
    assert third.tail(2).select("lower", "upper").rows() == [(0.0, 0.0)] * 2


def test_later_values_leave_earlier_bounds(tmp_path):
    """Bounds only read outcomes released before their origin."""
    data = _noise(3, [1.0, 5.0, 2.0])
    full = _run(data, 8, model=Ridge()).blend(level=0.8)
    cut = 62
    changed = _run(
        data.with_columns(
            y=pl.when(pl.col("ds") >= cut).then(99.0).otherwise("y")
        ),
        8,
        model=Ridge(),
    ).blend(level=0.8)
    before = pl.col("origin") <= cut
    names = ["prediction", "lower", "upper", "n_calibration"]
    testing.assert_frame_equal(
        changed.backtest.filter(before).select(names),
        full.backtest.filter(before).select(names),
    )
    assert not changed.future.equals(full.future)

    # A later forecast date reads the same saved errors for any subset.
    path = tmp_path / "bands.falak"
    model = full.deploy()
    model.save(path)
    loaded = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(loaded.predict(), full.future)
    testing.assert_frame_equal(
        loaded.predict(ids=["s01"], horizon=[2], levels=[0.8, 0.5]).head(1),
        full.future.filter(unique_id="s01", horizon=2).select(
            *loaded.predict(levels=[0.8]).columns[:-4],
            pl.lit(0.8).alias("level"),
            *names[1:],
        ),
    )
    new = _noise(4, [1.0, 5.0, 2.0], 90).filter(pl.col("ds") >= 70)
    fresh = loaded.recalibrate(new, windows=5)
    bounds = fresh.predict(level=0.9)
    assert bounds["n_calibration"].to_list() == [5] * 6
    assert bounds["upper"].null_count() == 0


def test_archives(tmp_path):
    """Older files keep separate errors and damaged ones are refused."""
    run = _run(_noise(5, [1.0, 2.0, 3.0]), 5, model=Ridge())
    path = tmp_path / "bands.falak"
    run.blend(level=0.8).deploy().save(path)
    block, payload = polars_archive.read(path)
    metadata = polars_archive.decode(block)
    assert metadata["calibration"].pop("shared") is True
    polars_archive.write(path, json.dumps(metadata).encode("ascii"), payload)
    old = forecast.PolarsRun.load_blend(path).predict()
    testing.assert_frame_equal(old, run.blend(by=_OWN, level=0.8).future)
    metadata["calibration"]["shared"] = "yes"
    polars_archive.write(path, json.dumps(metadata).encode("ascii"), payload)
    with pytest.raises(ValueError, match="calibration sharing"):
        forecast.PolarsRun.load_blend(path)


def test_extreme_values_raise():
    """Bounds beyond the largest number are an error, not infinity."""
    data = _noise(6, [1.0, 1.0, 1.0]).with_columns(
        y=pl.when(unique_id="s02").then(1.7e308).otherwise("y")
    )
    with pytest.raises(ValueError, match="float64|numeric range"):
        _run(
            data, 6, model=DummyRegressor(strategy="constant", constant=1.7e308)
        ).blend(level=0.8)
