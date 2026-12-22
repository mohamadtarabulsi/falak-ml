# SPDX-License-Identifier: SUL-1.0
"""Checks partial neural feedback against explicit recursive forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.joint_neural import joint_neural, load_joint_neural


@pytest.fixture(name="data")
def _panel():
    """Two series of daily demand with matching training cutoffs."""
    pytest.importorskip("torch")
    dates = pd.date_range("2025-01-01", periods=20)
    return pd.DataFrame(
        {
            "ds": [*dates, *dates],
            "unique_id": ["a"] * 20 + ["b"] * 20,
            "y": np.sin(np.arange(40)) + 10.0,
        }
    )


@pytest.mark.parametrize("bad", [0, -1, True, 4, 1.5])
def test_invalid_roll(bad):
    """Rolling must consume between one lead and the full direct block."""
    with pytest.raises(ValueError, match="roll_size"):
        forecast.neural("mlp", block_size=3, roll_size=bad)


def _manual(model, data, roll):
    chunks = []
    for start in range(0, 7, roll):
        values = model.predict(data, horizon=min(7 - start, 3))
        kept = values.groupby("unique_id").head(roll)
        chunks.append(kept)
        data = pd.concat(
            [data, kept.rename(columns={"prediction": "y"})],
            ignore_index=True,
        )
    return pd.concat(chunks)


def _ordered(frame):
    return frame.sort_values(["unique_id", "ds"]).reset_index(drop=True)


@pytest.mark.parametrize("joint", [False, True])
def test_partial_feedback(data, tmp_path, joint):
    """Refreshed windows match manually appended predictions at each step."""
    factory = joint_neural if joint else forecast.neural
    load = load_joint_neural if joint else forecast.load_neural
    model = factory(
        "mlp", context=5, block_size=3, epochs=1, likelihood="gaussian"
    ).fit(data)
    for size in (1, 2, 3):
        adjusted = model.with_roll_size(size)
        expected = _ordered(_manual(model, data, size))
        actual = _ordered(adjusted.predict(data, horizon=7))
        pd.testing.assert_frame_equal(actual, expected)
    assert model.recipe.roll_size is None
    path = tmp_path / "forecast.npz"
    model.with_roll_size(2).save(path)
    saved = load(path)
    assert saved.recipe.roll_size == 2
    assert saved.with_roll_size(None).recipe == model.recipe
    options = dict(horizon=7, num_samples=5, seed=42)
    samples = saved.predict_samples(data, **options)
    assert len(samples) == 70
    pd.testing.assert_frame_equal(
        samples,
        model.with_roll_size(2).predict_samples(data, **options),
        check_exact=True,
    )
    assert not samples.equals(model.predict_samples(data, **options))
    if not joint:
        values = saved.predict_parameters(data, horizon=7)
        np.testing.assert_allclose(
            values["loc"], saved.predict(data, horizon=7).prediction
        )
    with pytest.raises(ValueError, match="roll_size"):
        saved.with_roll_size(4)


def test_reports_and_quantiles(data):
    """Queries use the right dates and heads align with retained leads."""
    model = forecast.neural(
        "tft",
        context=5,
        block_size=3,
        epochs=1,
        likelihood="quantile",
        roll_size=2,
    ).fit(data)
    quantiles = model.predict_quantiles(data, horizon=5)
    median = quantiles.loc[quantiles["quantile"] == 0.5]
    point = model.predict(data, horizon=5)
    np.testing.assert_allclose(median.prediction, point.prediction)
    report = model.report(data, horizon=5)
    assert set(report.attention.block_start.dt.day) == {21, 23, 25}
    assert set(report.attention.query_ds.dt.day) == set(range(21, 26))
    assert set(report.selection.block_start.dt.day) == {21, 23, 25}


def test_onnx_quantiles(data, tmp_path):
    """Portable CPU inference keeps the same leads as the fitted model."""
    for module in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    model = forecast.neural(
        "mlp",
        context=5,
        block_size=3,
        epochs=1,
        likelihood="quantile",
        roll_size=2,
    ).fit(data)
    path = tmp_path / "portable.onnx"
    forecast.export_onnx(model, path, horizon=5)
    portable = forecast.load_onnx(path)
    for method in ("predict", "predict_quantiles"):
        pd.testing.assert_frame_equal(
            getattr(portable, method)(data),
            getattr(model, method)(data, horizon=5),
            atol=1e-5,
            rtol=1e-4,
        )
