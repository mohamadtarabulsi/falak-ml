# SPDX-License-Identifier: SUL-1.0
"""Verify inclusive tolerance rates and matched comparisons."""

import io

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.baselines import seasonal
from falak_ml.forecast.evaluation import evaluate
from falak_ml.forecast.runner import run
from falak_ml.forecast.tolerance import (
    plot_tolerance_curve,
    tolerance_curve,
)


def _point():
    dates = pd.date_range("2025-03-01", periods=4)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "model": "last",
            "origin": dates[[0, 0, 2, 2]],
            "horizon": [1, 2, 1, 2],
            "ds": dates,
            "available_at": dates,
            "actual": [0, 2, 4, 8],
            "reference": [0, 0, 2, 2],
            "prediction": [0, 0, 2, 2],
        }
    )


def test_thresholds_include_ties_and_do_not_change_counts_with_weights():
    """Hand calculation with two equal errors and unequal lead weights."""
    rows = _point()
    table = tolerance_curve(
        rows, thresholds=[0, 1, 2, 6], units="absolute", horizon_weight=[3, 1]
    )
    assert table.n.tolist() == [4] * 4
    assert table.n_within.tolist() == [1, 1, 3, 4]
    assert table.fraction.tolist() == [3 / 8, 3 / 8, 7 / 8, 1.0]
    assert table.tolerance.tolist() == [0, 1, 2, 6]
    assert set(table.units) == {"absolute"}
    without_second = tolerance_curve(rows, horizon_weight=[1, 0])
    assert without_second.n_within.tolist() == [1, 2]
    assert without_second.n.tolist() == [2, 2]


def test_actual_run_integrates_to_autc_for_each_group():
    """Step areas and scalar scores agree for both models and series."""
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 30),
            "ds": np.tile(pd.date_range("2024-03-01", periods=30), 2),
            "y": np.arange(60) ** 2 % 17,
        }
    )
    models = {"daily": seasonal(1), "weekly": seasonal(7)}
    backtest = run(
        data,
        models,
        horizon=2,
        windows=6,
        ensemble=False,
        select=False,
        level=None,
    ).backtest
    options = dict(by=["unique_id"], horizon_weight=[4, 3])
    curve = tolerance_curve(backtest, **options)
    scores = evaluate(backtest, extended=True, **options)
    assert len(scores) == 4
    for row in scores.itertuples():
        steps = curve.loc[
            (curve.model == row.model) & (curve.unique_id == row.unique_id)
        ]
        area = np.diff(steps.tolerance) @ steps.fraction.to_numpy()[:-1]
        assert area == pytest.approx(row.autc)


def test_medians_and_multiple_frames_on_matching_grids():
    """Point predictions and sample medians use the same targets."""
    point = _point()
    samples = pd.concat(
        [
            point.assign(
                model="samples", sample=i, prediction=point.actual + offset
            )
            for i, offset in enumerate([-3, 0, 10])
        ],
        ignore_index=True,
    )
    table = tolerance_curve(
        point, samples, units="absolute", by=["horizon"], thresholds=[0]
    ).set_index(["model", "horizon"])
    assert table.loc[("last", 1), "fraction"] == 0.5
    assert table.loc[("last", 2), "fraction"] == 0.0
    assert table.loc[("samples", 1), "fraction"] == 1.0
    assert table.loc[("samples", 2), "fraction"] == 1.0


def test_rejects_grid_mismatch_before_dropping_zero_weight_rows():
    rows = _point()
    other = rows.assign(model="other", actual=[0, 2, 4, 6])
    with pytest.raises(ValueError):
        tolerance_curve(rows, other, horizon_weight=[1, 0])


@pytest.mark.parametrize(
    "options",
    [
        {"by": ["ds"]},
        {"by": ["unique_id", "unique_id"]},
        {"units": "percentage"},
        {"thresholds": -1},
        {"thresholds": []},
        {"thresholds": [0.1, 0]},
        {"thresholds": [-1, 1]},
        {"thresholds": [1, 1]},
        {"thresholds": [np.nan]},
        {"thresholds": [True]},
        {"horizon_weight": [0, 0]},
        {"horizon_weight": [-1, 1]},
        {"horizon_weight": [1]},
    ],
)
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        tolerance_curve(_point(), **options)


def test_constant_groups_can_use_absolute_units():
    rows = _point().assign(actual=5.0, prediction=5.0)
    with pytest.raises(ValueError, match="absolute"):
        tolerance_curve(rows)
    curve = tolerance_curve(rows, units="absolute")
    assert curve.tolerance.tolist() == [0]
    assert curve.fraction.tolist() == [1]


@pytest.mark.skipif(
    np.finfo(np.longdouble).max == np.finfo(float).max,
    reason="Long double is as short as double here",
)
def test_extreme_errors_are_never_counted_as_exact_predictions():
    maximum = np.finfo(float).max
    rows = _point().assign(
        actual=[-maximum, 0, 0, maximum],
        prediction=[maximum, np.finfo(float).tiny, 0, maximum],
    )
    with pytest.raises(ValueError, match="float64"):
        tolerance_curve(rows, units="absolute")
    absolute = tolerance_curve(rows, units="absolute", thresholds=[0, maximum])
    assert absolute.n_within.tolist() == [2, 3]
    assert tolerance_curve(rows).n_within.tolist() == [2, 3, 3]


def test_plot_extends_shorter_series_and_aligns_steps():
    pytest.importorskip("matplotlib")
    baseline = _point()
    accurate = baseline.assign(model="near", prediction=baseline.actual + 1)
    figure = plot_tolerance_curve(
        baseline, accurate, units="absolute", by=["horizon"]
    )
    lines = figure.axes[0].lines
    assert len(lines) == 4
    for line in lines:
        assert line.get_drawstyle() == "steps-post"
        assert line.get_xdata()[-1] == 6
        assert line.get_ydata()[-1] == 1
        assert "horizon=" in line.get_label()
    image = io.BytesIO()
    figure.savefig(image, format="png")
    assert image.getvalue().startswith(b"\x89PNG")
    normalized = plot_tolerance_curve(baseline)
    assert normalized.axes[0].get_xlim() == (0, 1)
