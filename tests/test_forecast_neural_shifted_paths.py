# SPDX-License-Identifier: SUL-1.0
"""Verifies release-safe rolling forecasts across a fixed production gap."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _sales():
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], 30),
            "ds": list(pd.date_range("2025-01-01", periods=30)) * 2,
            "y": np.arange(60.0),
            "known_at": pd.Timestamp("2024-01-01"),
        }
    )
    data["available_at"] = data.ds
    data["promo"] = data.ds.dt.day % 3
    data["inventory"] = data.y + 20
    data["capacity"] = np.where(data.unique_id == "a", 80, 50)
    return data.sample(frac=1, random_state=11)


def _recipe():
    return forecast.neural(
        "gru",
        context=4,
        block_size=2,
        output_chunk_shift=2,
        epochs=1,
        seed=2,
        likelihood="gaussian",
    )


def _evaluate(data, model, **options):
    return forecast.neural_distribution(
        data,
        model,
        horizon=2,
        known=["promo"],
        past=["inventory"],
        static=["capacity"],
        calibration_windows=3,
        calibration_stride=1,
        num_samples=13,
        seed=12,
        **options,
    )


def test_paired_paths_and_evidence():
    """Checks leads, history caps and released errors."""
    pytest.importorskip("torch")
    data = _sales()
    result = _evaluate(data, _recipe(), windows=3, max_history=19)
    audit = result.calibration
    assert set(result.raw.horizon) == {3, 4}
    assert set(result.raw.origin.dt.day) == {23, 25, 27}
    assert (result.raw.n_train == 19).all()
    assert len(result.samples) == 2 * 3 * 2 * 2 * 13
    assert (
        result.raw.ds.dt.day
        == result.raw.origin.dt.day + result.raw.horizon - 1
    ).all()
    assert (audit.available_at < audit.origin).all()
    assert (audit.context_end < audit.calibration_origin).all()
    assert (
        audit.ds.dt.day == audit.calibration_origin.dt.day + audit.horizon - 1
    ).all()
    assert audit["rank"].between(0, 1).all()
    assert len(audit) == 2 * 3 * 3 * 2
    assert set(audit.calibration_origin.dt.day[audit.origin.dt.day == 27]) == {
        21,
        22,
        23,
    }
    assert (
        audit.actual == audit.ds.dt.day - 1 + 30 * (audit.unique_id == "a")
    ).all()
    summary = result.residuals(as_of="2025-01-29", last_points_only=True)
    assert set(summary.by_horizon.horizon) == {4}
    assert set(summary.rows.model) == {"raw", "calibrated"}
    assert summary.rows.available_at.max() < pd.Timestamp("2025-01-29")


def test_live_loaded_paths_and_calibration(tmp_path):
    """Reproduces the paired hindcast at deployment and rejects future fits."""
    pytest.importorskip("torch")
    data = _sales()
    frozen = _recipe().fit(
        data[data.ds.dt.day <= 20],
        known=["promo"],
        past=["inventory"],
        static=["capacity"],
    )
    frozen.save(tmp_path / "model.npz")
    loaded = forecast.load_neural(tmp_path / "model.npz")
    historical = _evaluate(data, loaded, windows=1)
    future = data.copy()
    future.loc[future.ds.dt.day >= 27, ["y", "available_at", "inventory"]] = (
        np.nan
    )
    live = _evaluate(future, loaded)
    pd.testing.assert_frame_equal(
        historical.samples.drop(columns=["actual", "available_at"]),
        live.samples,
    )
    pd.testing.assert_frame_equal(historical.calibration, live.calibration)
    with pytest.raises(ValueError, match="require windows"):
        live.residuals()
    with pytest.raises(ValueError, match="cutoff"):
        _evaluate(data, loaded, windows=2)
    with pytest.raises(ValueError, match="matching frequency"):
        forecast.neural_distribution(data, loaded, horizon=2, windows=1)


def test_sparse_raw_and_invalid_horizons():
    """Keeps a requested subset of shifted leads without a gap prediction."""
    pytest.importorskip("torch")
    history = _sales()[["unique_id", "ds", "y"]]
    output = forecast.neural_distribution(
        history, _recipe(), horizon=[2], num_samples=5
    )
    assert output.calibrated is None
    assert list(output.raw.horizon) == [4] * 10
    assert output.raw.ds.eq(pd.Timestamp("2025-02-03")).all()
    for horizon, message in [("4", "increasing leads"), (3, "block_size")]:
        with pytest.raises(ValueError, match=message):
            forecast.neural_distribution(history, _recipe(), horizon=horizon)
    with pytest.raises(ValueError, match="step requires"):
        forecast.neural_distribution(history, _recipe(), horizon=1, step=1)


@pytest.mark.parametrize(
    ("column", "day", "release", "message"),
    [
        ("available_at", 26, 27, "timely history"),
        ("available_at", 20, 21, "timely history"),
        ("known_at", 29, 27, "known_at"),
        ("known_at", 23, 21, "known_at"),
    ],
)
def test_rejects_late_features_and_labels(column, day, release, message):
    """A delay cannot silently extend the gap at either kind of origin."""
    pytest.importorskip("torch")
    data = _sales()
    data.loc[data.ds.dt.day == day, column] = pd.Timestamp(2025, 1, release)
    with pytest.raises(ValueError, match=message):
        _evaluate(data, _recipe(), windows=1)


def test_shifted_inputs_exclude_future_and_expired_history():
    """Later labels and observations before the cap cannot affect results."""
    pytest.importorskip("torch")
    data = _sales()
    data.loc[data.ds.dt.day == 24, "available_at"] = pd.Timestamp("2025-01-26")
    original = _evaluate(data, _recipe(), windows=1, max_history=19)
    audit = original.calibration
    assert audit.loc[audit.ds.dt.day == 24, "available_at"].dt.day.eq(26).all()
    data.loc[~data.ds.dt.day.between(8, 26), ["y", "inventory"]] += 300
    changed = _evaluate(data, _recipe(), windows=1, max_history=19)
    pd.testing.assert_series_equal(
        original.samples.prediction, changed.samples.prediction
    )
    pd.testing.assert_frame_equal(original.calibration, changed.calibration)
