# SPDX-License-Identifier: SUL-1.0
"""Checks paired miss rates against known up, down and flat moves."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _rows():
    """Builds six moves per origin, with one extra miss at each origin."""
    records = []
    for i, origin in enumerate(
        pd.date_range("2025-01-01", periods=7, freq="3D")
    ):
        for series in (0, 1):
            level = i - 100 * series
            for lead, move in enumerate((1, 0, -1), start=1):
                miss = series * 3 + lead <= i
                estimate = -move if move else 1
                for model, delta in (
                    ("flat", 0),
                    ("varying", estimate if miss else move),
                    ("correct", 100 * move),
                ):
                    records.append(
                        {
                            "model": model,
                            "unique_id": series,
                            "origin": origin,
                            "horizon": lead,
                            "ds": origin + pd.Timedelta(lead - 1, unit="D"),
                            "reference": level,
                            "actual": level + move,
                            "prediction": level + delta,
                        }
                    )
    return pd.DataFrame(records)


def _compare(rows):
    return forecast.compare(
        rows,
        reference="flat",
        direction=True,
        block_size=2,
        seed=83,
        resamples=500,
        confidence=0.90,
    )


def test_all_three_moves_with_paired_origin_blocks():
    """Reconstructs intervals independently from known miss counts."""
    rows = _rows().sample(frac=1, random_state=12)
    rows.index = pd.Index([0] * len(rows), name="model")
    unchanged = rows.copy()
    result = _compare(rows)
    pd.testing.assert_frame_equal(rows, unchanged)
    assert result.columns.tolist() == [
        "model",
        "reference",
        "n_origins",
        "miss_rate_gap",
        "lower",
        "upper",
    ]
    assert result.model.tolist() == ["correct", "varying"]
    assert result.reference.tolist() == ["flat", "flat"]
    assert result.n_origins.tolist() == [7, 7]
    # A flat prediction misses exactly four of the six moves per origin.
    columns = ["miss_rate_gap", "lower", "upper"]
    np.testing.assert_allclose(result.loc[0, columns].to_numpy(float), -4 / 6)
    starts = np.random.default_rng(83).integers(7, size=(500, 4))
    draws = (starts[:, :, None] + np.arange(2)) % 7
    gaps = ((draws.reshape(500, 8)[:, :7] - 4) / 6).mean(axis=1)
    lower, upper = np.quantile(gaps, [0.05, 0.95])
    np.testing.assert_allclose(
        result.loc[1, columns].to_numpy(float), [-1 / 6, lower, upper]
    )
    # 'correct' predicts every direction but overshoots nonzero changes.
    mae = forecast.compare(rows, reference="flat", block_size=2)
    assert mae.iloc[-1].model == "correct"
    assert mae.iloc[-1].mae_gap > 0


def test_overlapping_windows_with_a_release_delay():
    """Measures all leads against the last available training observation."""
    dates = pd.date_range("2025-01-01", periods=60)
    values = np.resize([3, 4, 2, 4, 1, 4, 3], len(dates))
    data = pd.DataFrame(
        {
            "ds": dates,
            "available_at": dates + pd.Timedelta(2, unit="D"),
            "y": values,
        }
    )
    models = {"flat": forecast.seasonal(1), "week": forecast.seasonal(7)}
    rows = forecast.backtest(data, models, windows=12, horizon=5, step=1)
    result = _compare(rows).set_index("model")
    week = rows[rows.model == "week"]
    last = week.origin - pd.Timedelta(3, unit="D")
    anchor = last.map(dict(zip(dates, values, strict=True)))
    np.testing.assert_array_equal(week.reference, anchor)
    actual = np.sign(week.actual - anchor)
    predicted = np.sign(week.prediction - anchor)
    gap = (actual != predicted).mean() - (actual != 0).mean()
    assert result.loc["week", "miss_rate_gap"] == pytest.approx(gap)


def test_extreme_moves_need_no_subtraction():
    """Compares levels without subtracting opposite float extremes."""
    rows = _rows()
    rows["actual"] = -1e308
    rows["reference"] = 1e308
    rows["prediction"] = np.where(rows.model == "flat", 1e308, -1e308)
    with np.errstate(over="raise"):
        result = _compare(rows)
    assert (result[["miss_rate_gap", "lower", "upper"]] == -1).all().all()


def test_flat_when_the_observation_is_exactly_unchanged():
    """Counts even a one-ULP difference as an upward move."""
    rows = _rows()
    rows["reference"] = 1.0
    rows["actual"] = 1.0
    rows["prediction"] = np.where(
        rows.model == "flat", 1.0, np.nextafter(1.0, 2.0)
    )
    result = _compare(rows)
    assert (result[["miss_rate_gap", "lower", "upper"]] == 1).all().all()


@pytest.mark.parametrize("flag", ["direction", 1, None])
def test_direction_requires_boolean(flag):
    with pytest.raises(ValueError, match="direction"):
        forecast.compare(
            _rows(), reference="flat", block_size=2, direction=flag
        )


@pytest.mark.parametrize(
    "transform",
    [
        lambda f: f.drop(columns="reference"),
        lambda f: f.assign(reference=np.nan),
        lambda f: f.assign(reference=-np.inf),
        lambda f: f.assign(reference="100"),
        lambda f: f.assign(reference=2**53 + 1),
        lambda f: f.assign(reference=f.reference + (f.horizon == 2)),
        lambda f: f.assign(reference=f.reference + (f.model == "flat")),
    ],
)
def test_rejects_invalid_or_inconsistent_reference_levels(transform):
    with pytest.raises(ValueError, match="reference|Missing"):
        _compare(transform(_rows()))
