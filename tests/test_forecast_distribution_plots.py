# SPDX-License-Identifier: SUL-1.0
"""Check sample pooling, independent components and strict publication times."""

import io

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.components import Components
from falak_ml.forecast.distribution_plots import plot_distribution

pytest.importorskip("matplotlib")

_DATES = pd.date_range("2025-03-01", periods=3)


@pytest.fixture(name="paths")
def _paths():
    """Provide nonoverlapping values across series to expose mixing."""
    values = np.array(
        [[[0, 1], [100, 102]], [[12, 13], [112, 114]], [[2, 3], [104, 106]]]
    )
    late = _DATES[2] + pd.Timedelta(hours=2)
    return Components(
        values,
        dates=_DATES,
        components=("east", "west"),
        available_at=np.array([list(_DATES), [_DATES[0], late, _DATES[2]]]).T,
    )


def _heights(axis):
    return [patch.get_height() for patch in axis.patches]


def test_complete_dates_across_selected_series(paths):
    """Reject the delayed middle cell across both series until publication."""
    cutoff = "2025-03-03T03:00:00+01:00"
    fig = plot_distribution(paths, as_of=cutoff, bins=2, threshold=2)
    east, west = fig.axes
    assert _heights(east) == [2, 2]
    assert _heights(west) == [2, 2]
    assert east.patches[0].get_x() == 0
    assert west.patches[0].get_x() == 100
    assert east.get_title(loc="left") == "east  ·  25.0% above 2"
    assert west.get_title(loc="left") == "west  ·  100.0% above 2"
    assert len(east.lines) == 1
    assert len(west.lines) == 0
    output = io.BytesIO()
    fig.savefig(output, format="png")
    assert output.getvalue().startswith(b"\x89PNG")
    eastern = plot_distribution(
        paths, as_of=cutoff, components=["east"], bins=2
    )
    assert _heights(eastern.axes[0]) == [4, 2]
    later = pd.Timestamp(cutoff) + pd.Timedelta(nanoseconds=1)
    assert _heights(plot_distribution(paths, as_of=later, bins=1).axes[1]) == [
        6
    ]


def test_single_date_forecast(paths):
    """Normalize each component independently without counting past draws."""
    frame = paths.to_samples(origin=_DATES[0], model="example")
    panel = Components.from_samples(frame)
    fig = plot_distribution(
        panel, date=_DATES[1], components=["west", "east"], bins=2, density=True
    )
    west, east = fig.axes
    assert _heights(west) == pytest.approx([0.5, 0.5])
    assert _heights(east) == pytest.approx([1.0, 1.0])
    assert west.patches[0].get_x() == 112
    assert west.get_ylabel() == "Probability density"
    with pytest.raises(ValueError, match="available_at"):
        plot_distribution(panel, as_of=_DATES[-1])


def test_constant_observations():
    """A constant signal keeps every observation in the histogram."""
    flat = Components(np.ones(3), dates=_DATES)
    fig = plot_distribution(flat, bins=3)
    assert _heights(fig.axes[0]) == [0, 3, 0]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"as_of": _DATES[0]}, "No complete dates"),
        ({"date": _DATES[1], "as_of": _DATES[-1]}, "No complete dates"),
        ({"date": "2026-09-10"}, "No timestamps"),
        ({"bins": 0}, "positive integer"),
        ({"bins": True}, "positive integer"),
        ({"bins": 1100}, "at most"),
        ({"threshold": True}, "finite"),
        ({"threshold": np.nan}, "finite"),
        ({"threshold": np.timedelta64(1, "D")}, "finite"),
    ],
)
def test_invalid_inputs(paths, options, message):
    with pytest.raises(ValueError, match=message):
        plot_distribution(paths, **options)


def test_types(paths):
    with pytest.raises(TypeError, match="Components"):
        plot_distribution(paths.to_array())
    with pytest.raises(TypeError, match="density"):
        plot_distribution(paths, density=0)
