# SPDX-License-Identifier: SUL-1.0
"""Check linked cursors, decision statistics and outcome visibility."""

import io

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.components import Components
from falak_ml.forecast import explore_forecast

plt = pytest.importorskip("matplotlib.pyplot")
events = pytest.importorskip("matplotlib.backend_bases")

_DATES = pd.date_range("2026-02-10", periods=3)


@pytest.fixture(autouse=True)
def _close():
    """Close all generated figures after the test."""
    yield
    plt.close("all")


@pytest.fixture(name="data")
def _data():
    """Use different units for each store to reveal accidental pooling."""
    return Components(
        np.arange(18).reshape((3, 2, 3)),
        dates=_DATES,
        components=["west", "east"],
        available_at=np.repeat(_DATES.to_numpy()[:, None], 2, axis=1),
    )


@pytest.fixture(name="actuals")
def _actuals():
    """Include a late measurement and no first-day east measurement."""
    return pd.DataFrame(
        {
            "unique_id": ["west", "west", "east", "east"],
            "ds": [_DATES[0], _DATES[2], _DATES[1], _DATES[2]],
            "y": [1, 10000, 10.5, 18],
            "available_at": [_DATES[0], "2026-02-14", _DATES[1], _DATES[2]],
        },
        index=[2, 4, 2, 1],
    )


def test_decisions(data, actuals):
    """Compare all interval, error and risk statistics to hand calculations."""
    chart = explore_forecast(
        data,
        actuals=actuals,
        level=0.5,
        threshold={"west": 1, "east": 12},
        components=["east", "west"],
        as_of="2026-02-14",
    )
    first = chart.select("2026-02-10T01:00:00+01:00")
    assert first.index.tolist() == ["east", "west"]
    assert first.loc["west", "exceedance"] == pytest.approx(1 / 3)
    assert first.loc["west", "expected_excess"] == pytest.approx(1 / 3)
    assert first.loc["east", "expected_excess"] == 0
    assert pd.isna(first.loc["east", "covered"])
    last = chart.select(_DATES[2])
    assert last.loc["east", "exceedance"] == 1
    assert last.loc["east", "expected_excess"] == 4
    assert last.loc["east", "error"] == -2
    assert pd.isna(last.loc["west", "error"])
    assert pd.isna(last.loc["west", "actual"])
    assert list(chart.summary.observed) == [2, 1]
    assert list(chart.summary.mae) == [1.25, 0]
    assert list(chart.summary.bias) == [-1.25, 0]
    assert list(chart.summary.coverage) == [0.5, 1]
    assert list(chart.summary.mean_width) == [1, 1]
    assert "Mean excess 4" in chart.figure.axes[0].get_title(loc="right")
    assert chart.figure.axes[1].get_ylim()[1] < 100
    last.loc["east", "error"] = 111
    detached = chart.details
    detached.loc[("east", _DATES[2]), "error"] = 111
    assert chart.summary.loc["east", "bias"] == -1.25


def test_mouse_and_keys(data, actuals):
    """Exercise real Matplotlib event dispatch and shared zoom."""
    chart = explore_forecast(data, actuals=actuals, as_of="2026-02-14")
    canvas = chart.figure.canvas
    canvas.draw()
    first, second = chart.figure.axes
    full = first.get_xlim()
    x, y = second.transAxes.transform((0.5, 0.5))
    move = events.MouseEvent("motion_notify_event", canvas, x, y)
    canvas.callbacks.process(move.name, move)
    assert chart.selected == _DATES[1]
    for axis in (first, second):
        assert axis.lines[-1].get_xdata()[0] == _DATES[1]
    zoom = events.MouseEvent("scroll_event", canvas, x, y, step=1)
    canvas.callbacks.process(zoom.name, zoom)
    assert first.get_xlim() == second.get_xlim() != full
    worst = events.KeyEvent("key_press_event", canvas, "w")
    canvas.callbacks.process(worst.name, worst)
    assert chart.selected == _DATES[2]
    assert first.get_xlim() == full
    canvas.callbacks.process(zoom.name, zoom)
    reset = events.KeyEvent("key_press_event", canvas, "r")
    canvas.callbacks.process(reset.name, reset)
    assert second.get_xlim() == full
    chart.disconnect()
    canvas.callbacks.process(move.name, move)
    assert chart.selected == _DATES[2]
    with pytest.raises(ValueError, match="forecast date"):
        chart.select("2026-05-01")


def test_backtest(data):
    """Honor embedded outcome releases even after path rows are shuffled."""
    frame = data.to_samples(origin="2026-02-09", model="shop")
    frame["actual"] = 11.0
    frame["available_at"] = frame.ds
    frame.loc[frame.unique_id == "east", "available_at"] = _DATES[-1]
    chart = explore_forecast(
        frame.sample(frac=1, random_state=6), as_of=_DATES[2], threshold=4
    )
    assert chart.summary.loc["west", "observed"] == 2
    assert chart.summary.loc["east", "observed"] == 0
    assert pd.isna(chart.summary.loc["east", "coverage"])
    assert chart.summary.loc["west", "mae"] == 7
    with pytest.raises(ValueError, match="already include"):
        explore_forecast(frame, actuals=data)
    with pytest.raises(ValueError, match="origin follows"):
        explore_forecast(frame, as_of="2026-01-01")
    with pytest.raises(ValueError, match="single model"):
        explore_forecast(pd.concat([frame, frame.assign(model="other")]))
    with pytest.raises(ValueError, match="single model"):
        explore_forecast(
            pd.concat([frame, frame.assign(origin=pd.Timestamp("2026-02-08"))])
        )


def test_one_date(data):
    """A single date still has an interval, median and exportable figure."""
    last = data.select(start=_DATES[-1], components=["west"])
    actual = last.select(samples=[2])
    chart = explore_forecast(last, actuals=actual)
    assert chart.summary.loc["west", "mae"] == 1
    output = io.BytesIO()
    chart.figure.savefig(output, format="png")
    assert len(output.getvalue()) > 1000
    hidden = explore_forecast(last)
    assert hidden.details.actual.isna().all()
    assert "threshold" not in hidden.details


def test_inputs(data, actuals):
    """Reject ambiguous releases, invalid model choice and missing limits."""
    with pytest.raises(ValueError, match="before as_of"):
        explore_forecast(data, as_of=_DATES[-1])
    with pytest.raises(ValueError, match="at least two"):
        explore_forecast(data.select(samples=[0]))
    with pytest.raises(ValueError, match="deterministic"):
        explore_forecast(data, actuals=data)
    with pytest.raises(ValueError, match="available_at"):
        explore_forecast(
            data,
            actuals=actuals.drop(columns="available_at"),
            as_of="2026-03-01",
        )
    with pytest.raises(ValueError, match="precedes"):
        explore_forecast(
            data, actuals=actuals.assign(available_at="2024-01-01")
        )
    with pytest.raises(ValueError, match="unique actuals"):
        explore_forecast(data, actuals=pd.concat([actuals, actuals]))
    with pytest.raises(ValueError, match="overlapping"):
        explore_forecast(data, actuals=actuals.assign(unique_id="central"))
    with pytest.raises(ValueError, match="threshold"):
        explore_forecast(data, threshold={"west": 1})
    with pytest.raises(ValueError, match="finite"):
        explore_forecast(data, threshold=np.inf)
    with pytest.raises(ValueError, match="quantiles"):
        explore_forecast(data, level=1)
