# SPDX-License-Identifier: SUL-1.0
"""Checks paired native and calibrated paths and their rank evidence."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _panel():
    """Returns an unsorted panel with a two-day release delay."""
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], 34),
            "ds": list(pd.date_range("2026-01-01", periods=34)) * 2,
            "y": np.arange(68, dtype=float) % 9,
            "known_at": pd.Timestamp("2025-12-01"),
        }
    )
    data["event"] = (data.ds.dt.day % 7 == 2).astype(int)
    data["available_at"] = data.ds + np.timedelta64(2, "D")
    return data.sample(frac=1, random_state=33)


def _recipe():
    return forecast.neural(
        "deepar",
        likelihood="negative_binomial",
        epochs=2,
        hidden_size=8,
        context=6,
        block_size=3,
        calendar=False,
        validation_windows=1,
    )


def _evaluate(data, model, windows=1):
    return forecast.neural_distribution(
        data,
        model,
        horizon=2,
        windows=windows,
        known=["event"],
        calibration_windows=3,
        calibration_stride=1,
        num_samples=39,
        seed=91,
    )


def test_frozen_deployment_matches_historical_simulation(tmp_path):
    """Freezes weights before calibration, then recreates the Feb 2 issue."""
    pytest.importorskip("torch")
    data = _panel()
    recipe = _recipe()
    result = _evaluate(data, recipe)
    # At Feb 2, Jan 30 is the last released target. With stride one the
    # three two-day calibration windows run from Jan 27 through Jan 30.
    frozen = recipe.fit(data[data.ds < "2026-01-27"], known=["event"])
    frozen.save(tmp_path / "model.npz")
    loaded = forecast.load_neural(tmp_path / "model.npz")
    data.loc[data.ds >= "2026-02-02", "y"] = np.nan
    data.loc[data.ds >= "2026-02-02", "available_at"] = pd.NaT
    # These two bridge labels are unreleased at the deployment origin.
    data.loc[data.ds.between("2026-01-31", "2026-02-01"), "y"] = 10000
    live = _evaluate(data, loaded, windows=None)
    pd.testing.assert_frame_equal(
        result.samples.drop(columns=["actual", "available_at"]), live.samples
    )
    pd.testing.assert_frame_equal(result.calibration, live.calibration)
    assert not live.raw.prediction.equals(live.calibrated.prediction)
    raw = forecast.neural_distribution(
        data,
        loaded,
        horizon=2,
        known=["event"],
        num_samples=39,
        seed=91,
    )
    assert raw.calibrated is None
    assert raw.calibration.empty
    pd.testing.assert_frame_equal(raw.samples, live.raw)
    adjusted = forecast.neural_samples(
        loaded,
        num_samples=39,
        seed=91,
        calibration_windows=3,
        calibration_stride=1,
    )
    expected = forecast.probabilistic(
        data, {"calibrated": adjusted}, horizon=2, known=["event"]
    )
    pd.testing.assert_frame_equal(expected, live.calibrated)


def test_release_audit_and_identical_sample_ids():
    """Reconciles each rank to the published target and its inner origin."""
    pytest.importorskip("torch")
    data = _panel()
    result = _evaluate(data, _recipe())
    assert isinstance(result, forecast.NeuralDistribution)
    audit = result.calibration
    assert len(audit) == 3 * 2 * 2
    assert audit["calibration_origin"].min() == pd.Timestamp("2026-01-27")
    assert (audit.available_at < audit.origin).all()
    assert (
        audit.context_end + np.timedelta64(3, "D") == audit.calibration_origin
    ).all()
    assert (
        (audit["ds"] - audit["calibration_origin"])
        .dt.days.eq(audit.horizon - 1)
        .all()
    )
    source = audit.merge(
        data, on=["unique_id", "ds", "available_at"], validate="m:1"
    )
    assert len(source) == len(audit)
    np.testing.assert_array_equal(source.actual, source.y)
    assert audit["rank"].between(0, 1).all()
    assert np.isfinite(audit["raw_median"]).all()
    assert (result.samples.prediction % 1 == 0).all()
    keys = ["origin", "unique_id", "ds", "horizon", "sample"]
    pd.testing.assert_frame_equal(result.raw[keys], result.calibrated[keys])
    assert result.raw["sample"].nunique() == 39


def test_sparse_leads_multiple_issues():
    """Uses gapped calibration windows and omits unrequested leads."""
    pytest.importorskip("torch")
    result = forecast.neural_distribution(
        _panel(),
        _recipe(),
        horizon=[1, 3],
        known=["event"],
        windows=2,
        step=1,
        num_samples=29,
        calibration_windows=2,
        calibration_stride=4,
    )
    scores = forecast.distribution_scores(result.samples, by=["horizon"])
    assert set(scores.horizon) == {1, 3}
    assert set(scores.model) == {"raw", "calibrated"}
    assert scores.n.eq(4).all()
    audit = result.calibration
    assert len(audit) == 2 * 2 * 2 * 2
    assert set(audit.horizon) == {1, 3}
    for origin, rows in audit.groupby("origin"):
        assert rows.available_at.max() < origin
        assert (
            rows.calibration_origin.max() - rows.calibration_origin.min()
            == np.timedelta64(4, "D")
        )


def test_late_covariates_and_prior_fit_overlap():
    """Refuses models or inputs acquired after the initial rank forecast."""
    pytest.importorskip("torch")
    data = _panel()
    recipe = _recipe()
    fitted = recipe.fit(data[data.ds < "2026-01-28"], known=["event"])
    with pytest.raises(ValueError, match="Calibration must follow"):
        _evaluate(data, fitted)
    data.loc[data.ds == "2026-01-28", "known_at"] = pd.Timestamp("2026-01-27")
    with pytest.raises(ValueError, match="known_at must precede"):
        _evaluate(data, recipe)


@pytest.mark.parametrize("stride", [0, -1, True, 1.5])
def test_invalid_stride(stride):
    """Rejects nonpositive or nonintegral strides before loading PyTorch."""
    with pytest.raises(ValueError, match="calibration_stride"):
        forecast.neural_distribution(
            _panel(),
            _recipe(),
            horizon=1,
            calibration_windows=2,
            calibration_stride=stride,
        )


def test_calibration_disabled():
    """Rejects stride when there are no calibration windows."""
    with pytest.raises(ValueError, match="requires calibration_windows"):
        forecast.neural_samples(_recipe(), calibration_stride=1)
