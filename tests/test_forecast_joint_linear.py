# SPDX-License-Identifier: SUL-1.0
"""Joint linear projections, partial direct blocks and multivariate paths."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.joint_neural import joint_neural

torch = pytest.importorskip("torch")
backend = pytest.importorskip("falak_ml.forecast._joint_neural_backend")


def _recipe(name, **kwargs):
    options = {"kernel_size": 4} if name == "dlinear" else {}
    return joint_neural(
        name,
        context=5,
        block_size=3,
        calendar=False,
        epochs=2,
        **options,
        **kwargs,
    )


def _project(layer, data):
    return data @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()


@pytest.mark.parametrize("name", ["dlinear", "nlinear"])
def test_joint_projection(name):
    """Checks mixed-channel layouts and even-window endpoint handling."""
    recipe = _recipe(name, likelihood=None).recipe
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(712)
        model = backend.network(recipe, size=2, channels=7, layout=(1, 1))
        inputs = torch.randn(4, 5, 11)
        future = torch.randn(4, 3, 7)
    source = inputs.numpy()
    history = np.concatenate((source[..., :2], source[..., 4:9]), axis=2)
    if name == "dlinear":
        padded = np.pad(history, ((0, 0), (1, 2), (0, 0)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 4, axis=1)
        trend = windows.mean(-1)
        projection = _project(model.linear_trend, trend.reshape(4, -1))
        projection += _project(
            model.linear_seasonal, (history - trend).reshape(4, -1)
        )
    else:
        projection = _project(model.layer, history.reshape(4, -1))
    expected = projection.reshape(4, 3, 2)
    expected += _project(model.linear_fut_cov, future.numpy()[..., :3])
    static = _project(model.linear_static_cov, source[:, 0, -2:])
    expected += static.reshape(4, 3, 2)
    for count in (3, 1):
        actual = model(inputs, future[:, :count]).detach().numpy()
        np.testing.assert_allclose(actual, expected[:, :count], atol=1e-6)


@pytest.mark.parametrize("name", ["dlinear", "nlinear"])
def test_student_paths_without_external_features(name):
    """Fits Student marginals and simulates beyond the direct block."""
    data = pd.DataFrame(
        {
            "ds": np.tile(pd.date_range("2025", periods=32), 2),
            "unique_id": np.repeat(["east", "west"], 32),
            "y": np.sin(np.arange(64)),
        }
    )
    model = _recipe(name, const_init=True, likelihood="student_t").fit(data)
    draws = model.predict_samples(data, horizon=4, num_samples=11, seed=3)
    assert len(draws) == 88
    assert np.isfinite(draws["prediction"]).all()
    moments = model.predict_parameters(data, horizon=4)
    assert len(moments) == 16
    assert (moments["df"] > 2).all()
