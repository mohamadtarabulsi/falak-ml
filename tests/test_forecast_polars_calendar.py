# SPDX-License-Identifier: SUL-1.0
"""Check calendar-based Polars horizons against independent UTC schedules."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import polars_archive, polars_input

pl = pytest.importorskip("polars")


def _dates(freq, count=60, start="1968-01-01"):
    anchor = f"{start} 01:02:03.000000009"
    times = pd.date_range(anchor, periods=count, freq=freq)
    return pl.Series("ds", times.to_numpy(dtype="datetime64[ns]"))


def _rows(times, name="a"):
    index = np.arange(len(times))
    return pl.DataFrame(
        {"unique_id": [name] * len(times), "ds": times, "y": index + index % 3}
    )


@pytest.mark.parametrize(
    "freq",
    [
        "B",
        "3B",
        "W",
        "W-FRI",
        "2W-MON",
        "MS",
        "ME",
        "2ME",
        "QS",
        "QE",
        "YS",
        "2YE",
    ],
)
def test_grid(freq):
    """Retain nanoseconds across pre-epoch dates, leap years and weekends."""
    dates = _dates(freq)
    actual = polars_input.calendar(dates.head(4), 4, 56, freq)
    assert actual.equals(dates)


@pytest.mark.parametrize("freq", ["B", "ME", "QS", "W-MON", "YE"])
def test_calibration_archive(freq, tmp_path):
    """Replay validation and resume calibrated updates on the same grid."""
    rows = _rows(_dates(freq))
    opts = dict(horizon=[1, 3], freq=freq, windows=5, level=0.6)
    result = forecast.calibrate_polars(rows.head(52), **opts)
    reference = forecast.polars_run(rows.head(52), **opts).future
    assert result.predict().select(reference.columns).equals(reference)
    result.update(rows.slice(52, 4))
    path = tmp_path / "model.falak"
    result.save(path)
    copy = forecast.CalibratedPolars.load(path)
    assert copy.predict().equals(result.predict())
    copy.update(rows.slice(56, 1))
    assert copy.predict()["ds"].equals(rows["ds"].gather([57, 59]))


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_two_month_transfer(strategy, tmp_path):
    """Catch phase drift in truncated histories whose first month moved."""
    opts = dict(horizon=3, freq="2ME", strategy=strategy, keep_last_n=12)
    dates = _dates("2ME")
    fitted = forecast.fit_polars(_rows(dates.head(34)), **opts)
    fitted.update(_rows(dates.slice(34, 3)))
    path = tmp_path / "model.falak"
    fitted.save(path)
    copy = fitted.load(path)
    assert copy.predict().equals(fitted.predict())
    moved = copy.transfer(_rows(dates.slice(14, 24), "b"))
    assert moved.predict()["ds"].equals(dates.slice(38, 3))
    opposite = _dates("2ME", count=40, start="1968-02-01")
    with pytest.raises(ValueError, match="fitted calendar"):
        copy.transfer(_rows(opposite, "c"))


@pytest.mark.parametrize("freq,days", [("ME", 29), ("B", 1)])
def test_varying_release_offsets(freq, days):
    """Even equal publication delays cross different numbers of steps."""
    dates = _dates(freq)
    rows = _rows(dates.head(50)).with_columns(
        available_at=pl.col("ds") + pl.duration(days=days, time_unit="ns")
    )
    aligned = polars_input.align(rows, freq, 5)
    expected = np.searchsorted(
        dates.to_numpy(), rows["available_at"].to_numpy(), side="right"
    )
    offsets = np.unique(expected - np.arange(50))
    np.testing.assert_array_equal(offsets, [1, 2])
    np.testing.assert_array_equal(aligned.frame["release"], expected)


@pytest.mark.parametrize(
    "wrong,requested", [("D", "B"), ("MS", "ME"), ("2B", "B"), ("W-MON", "W")]
)
def test_invalid_anchor(wrong, requested):
    """Reject weekend rows, gaps and shifted anchors before training."""
    with pytest.raises(ValueError, match="regular calendar"):
        forecast.fit_polars(_rows(_dates(wrong)), horizon=1, freq=requested)


@pytest.mark.parametrize("freq", ["ME", "B", "W-FRI"])
def test_calendar_overflow(freq):
    """Reject a forecast outside the representable timestamp range."""
    times = _dates(freq, count=1, start="2262-03-01")
    with pytest.raises(ValueError, match="nanosecond range"):
        polars_input.calendar(times, 1, 50, freq)


@pytest.mark.parametrize("freq", ["B", "2B", "ME", "QS", "YE"])
def test_resume_staggered_releases(freq, tmp_path):
    """Rejoin unequal release calendars across a change in step duration."""
    dates = _dates(freq)
    early, late = _rows(dates), _rows(dates, "b")
    fitted = forecast.fit_polars(
        pl.concat([early.head(40), late.head(40)]), freq=freq, horizon=3
    )
    stream = forecast.incremental_polars(fitted).update(early.slice(40, 1))
    path = tmp_path / "stream.falak"
    stream.save(path)
    restored = forecast.IncrementalPolars.load(path)
    assert restored.origins["origin"].equals(dates.slice(40, 2).reverse())
    assert restored.predict().equals(stream.predict())
    restored.update(late.slice(40, 1))
    assert restored.origins["origin"].unique().equals(dates.slice(41, 1))
    expected = fitted.update(pl.concat([early.slice(40, 1), late.slice(40, 1)]))
    assert restored.predict().equals(expected.predict())


def test_resume_calendar_blend(tmp_path):
    """Preserve a blend across a 30-day month followed by a 31-day month."""
    dates = _dates("ME")
    rows = pl.concat([_rows(dates.head(40), key) for key in ("a", "b")])
    run = forecast.polars_run(
        rows,
        {"light": Ridge(alpha=0.1), "strong": Ridge(alpha=5)},
        freq="ME",
        horizon=[1, 3],
        windows=4,
        step=1,
    )
    deployed = run.blend().deploy().update(_rows(dates).slice(40, 1))
    path = tmp_path / "blend.falak"
    deployed.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    assert restored.predict().equals(deployed.predict())


def test_distinct_month_phases(tmp_path):
    """Reject staggered streams with different every-other-month anchors."""
    path = tmp_path / "stream.falak"

    def save(start):
        dates = _dates("2ME", start=start)
        rows = pl.concat([_rows(dates.head(40), key) for key in ("a", "b")])
        fitted = forecast.fit_polars(rows, freq="2ME", horizon=1)
        stream = forecast.incremental_polars(fitted)
        stream.update(_rows(dates).slice(40, 1)).save(path)
        block, payload = polars_archive.read(path)
        return polars_archive.decode(block), payload

    data, payload = save("1968-01-01")
    offset, _ = save("1968-02-01")
    data["parts"][1] = offset["parts"][1]
    polars_archive.write(path, json.dumps(data).encode(), payload)
    with pytest.raises(ValueError, match="batch calendar"):
        forecast.IncrementalPolars.load(path)
