# SPDX-License-Identifier: SUL-1.0
"""Checks dropout training, path simulation and restoration of local streams."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.fixture(name="data")
def _data():
    """A two-series panel with enough data to hold out complete windows."""
    pytest.importorskip("torch")
    dates = pd.date_range("2024-10-01", periods=24)
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 24 + ["b"] * 24,
            "ds": [*dates, *dates],
            "y": np.cos(np.arange(48)) + 5.0,
        }
    )


@pytest.mark.parametrize("rate", [False, 1, -0.01, np.nan, np.inf, "0.2", None])
def test_invalid_rate(rate):
    """A dropout rate is a finite fraction strictly below one."""
    with pytest.raises(ValueError, match="dropout"):
        forecast.neural("mlp", dropout=rate)


@pytest.mark.parametrize(
    ("name", "family", "message"),
    [
        ("dlinear", None, "work with 'dlinear'"),
        ("nlinear", None, "work with 'nlinear'"),
        ("deepar", None, "work with likelihood='"),
        ("tft", "quantile", "work with likelihood='quantile'"),
        ("gru", "gaussian", "work with likelihood='gaussian'"),
    ],
)
def test_unsupported_dropout(name, family, message):
    """Says whether the linear model or the likelihood is in the way."""
    with pytest.raises(ValueError, match=message):
        forecast.neural(name, likelihood=family, dropout=0.25)


@pytest.mark.parametrize(
    "name",
    [
        "mlp",
        "gru",
        "lstm",
        "rnn",
        "tcn",
        "tide",
        "tsmixer",
        "nbeats",
        "nbeats_interpretable",
        "nhits",
        "tft",
        "transformer",
        "patchtst",
    ],
)
def test_dropout_samples(name, data):
    """Every supported architecture draws distinct trajectories per series."""
    model = forecast.neural(
        name, context=7, block_size=2, epochs=1, hidden_size=12, dropout=0.3
    ).fit(data)
    predicted = model.predict(data, horizon=5)
    paths = model.predict_samples(data, horizon=5, num_samples=20, seed=45)
    assert np.isfinite(paths.prediction).all()
    assert len(paths) == 200
    assert paths.groupby(["unique_id", "sample"]).size().eq(5).all()
    assert paths.groupby(["unique_id", "ds"]).prediction.nunique().gt(1).all()
    pd.testing.assert_frame_equal(
        predicted, model.predict(data, horizon=5), check_exact=True
    )


def test_resumption_and_simulation(data, tmp_path):
    """Epoch checkpoints and Monte Carlo seeds each reproduce a local stream."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "epoch.npz"
    path = tmp_path / "model.npz"
    recipe = forecast.neural(
        "mlp",
        context=5,
        block_size=3,
        roll_size=2,
        batch_size=7,
        validation_windows=1,
        epochs=3,
        dropout=np.float32(0.2),
    )
    before = torch.get_rng_state()
    direct = recipe.fit(data)
    plain = dataclasses.replace(recipe, dropout=0.0).fit(data)
    assert not direct.predict(data, horizon=4).equals(
        plain.predict(data, horizon=4)
    )
    dataclasses.replace(recipe, epochs=1).fit(data, checkpoint=checkpoint)
    resumed = recipe.fit(data, checkpoint=checkpoint, resume=True)
    assert resumed.training == direct.training
    resumed.save(path)
    loaded = forecast.load_neural(path)
    options = dict(horizon=4, num_samples=131)
    expected = direct.predict_samples(data, seed=1, **options)
    actual = loaded.predict_samples(data, seed=1, **options)
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    other = loaded.predict_samples(data, seed=2, **options)
    assert not actual.equals(other)
    levels = (0.1, 0.9)
    summaries = loaded.predict_samples(
        data, quantiles=levels, seed=1, **options
    )
    groups = expected.groupby(["unique_id", "ds"]).prediction
    np.testing.assert_allclose(
        summaries.prediction.to_numpy(), groups.quantile(levels).to_numpy()
    )
    assert torch.equal(before, torch.get_rng_state())


def test_calibrated_dropout(data):
    """Calibrates the dropout sampler on earlier validation origins."""
    recipe = forecast.neural(
        "mlp", context=5, block_size=2, epochs=1, dropout=0.25
    )
    sampler = forecast.neural_samples(
        recipe, calibration_windows=2, seed=1, num_samples=21
    )
    result = forecast.probabilistic(data, {"mc": sampler}, horizon=2, windows=2)
    assert np.isfinite(result.prediction).all()
