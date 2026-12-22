# SPDX-License-Identifier: SUL-1.0
"""Compare attention charts with model traces and mask violations."""

import dataclasses
import io

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.attention_plots import plot_attention

pytest.importorskip("matplotlib")
pytest.importorskip("torch")


def _report(name, *, conditional=False, block_size=3):
    """Fit two series and capture one or more prediction blocks."""
    days = np.arange(20)
    first = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=len(days)),
            "unique_id": "north",
            "y": 10 + np.cos(days),
        }
    )
    data = pd.concat([first, first.assign(unique_id="south", y=days)])
    config = (
        {"likelihood": "quantile", "quantile_levels": (0.25, 0.5, 0.75)}
        if conditional
        else {}
    )
    model = forecast.neural(
        name,
        context=8,
        block_size=block_size,
        hidden_size=8,
        epochs=1,
        **config,
    ).fit(data)
    return model.report(data, horizon=block_size * 2)


@pytest.fixture(scope="module", name="report")
def _temporal_fusion():
    return _report("tft")


def _matrix(figure):
    image = io.BytesIO()
    figure.savefig(image, format="png")
    assert image.tell() > 1000
    return figure.axes[0].collections[0].get_array().ravel()


def test_temporal_fusion(report):
    """Check attention and each channel average independently."""
    block = pd.Timestamp("2026-01-24")
    figure = plot_attention(
        report,
        unique_id="north",
        block_start="2026-01-23T22:00:00-02:00",
        top=1,
    )
    rows = report.attention
    chosen = rows[(rows.block_start == block) & (rows.unique_id == "north")]
    expected = chosen.sort_values(["query_ds", "key_ds"]).weight
    np.testing.assert_allclose(_matrix(figure), expected)
    assert len(figure.axes[0].lines) == 1
    assert len(figure.axes) == 4
    rows = report.selection
    chosen = rows[(rows.block_start == block) & (rows.unique_id == "north")]
    for axis, (stage, group) in zip(figure.axes[1:3], chosen.groupby("stage")):
        assert stage.title() in axis.get_title(loc="left")
        bars = [bar.get_width() for bar in axis.patches]
        assert bars[-1] == pytest.approx(
            100 * group.groupby("feature").weight.mean().max()
        )
        assert sum(bars) == pytest.approx(100)
        assert len(bars) == 2


def test_patch():
    """Each channel and quantile has an independent attention map."""
    result = _report("patchtst", conditional=True)
    selection = {"unique_id": "south", "block_start": "2026-01-21"}
    with pytest.raises(ValueError, match="condition"):
        plot_attention(result, **selection)
    with pytest.raises(ValueError, match="channel"):
        plot_attention(result, **selection, condition=0.75)
    figure = plot_attention(result, **selection, condition=0.75, channel="y")
    rows = result.attention
    rows = rows[
        rows.condition.eq(0.75)
        & rows.channel.eq("y")
        & rows.unique_id.eq("south")
        & rows.block_start.eq("2026-01-21")
    ]
    expected = rows.sort_values(["query_start", "key_start"]).weight
    np.testing.assert_allclose(_matrix(figure), expected)
    assert " – " in figure.axes[0].get_xticklabels()[0].get_text()
    assert len(figure.axes) == 2


def test_transformer():
    """One query must occupy the full height of the mesh."""
    result = _report("transformer", block_size=1)
    figure = plot_attention(result, unique_id="north", block_start="2026-01-21")
    assert sum(_matrix(figure)) == pytest.approx(1.0)
    coordinates = figure.axes[0].collections[0].get_coordinates()
    assert np.ptp(coordinates[:, :, 1]) == 1


def test_select_one(report):
    with pytest.raises(ValueError, match="one unique_id"):
        plot_attention(report)
    with pytest.raises(ValueError, match="one block_start"):
        plot_attention(report, unique_id="north")
    with pytest.raises(ValueError, match="No attention"):
        plot_attention(report, unique_id="east")
    with pytest.raises(ValueError, match="no channel"):
        plot_attention(
            report, unique_id="north", block_start="2026-01-21", channel="y"
        )


def test_invalid_weights(report):
    options = {"unique_id": "north", "block_start": "2026-01-21"}
    missing = report.attention.assign(weight=0)
    with pytest.raises(ValueError, match="summing"):
        plot_attention(
            dataclasses.replace(report, attention=missing), **options
        )
    duplicates = pd.concat([report.selection] * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        plot_attention(
            dataclasses.replace(report, selection=duplicates), **options
        )
