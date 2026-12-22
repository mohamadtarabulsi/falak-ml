# SPDX-License-Identifier: SUL-1.0
"""Checks TiDE projections, release guards and archive compatibility."""

import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_OPTIONS = {
    "temporal_width_past": 3,
    "temporal_width_future": 4,
    "temporal_hidden_size_past": 9,
    "temporal_hidden_size_future": 7,
    "use_layer_norm": True,
}


def _recipe(tide, **settings):
    pytest.importorskip("torch")
    return forecast.neural(
        "tide",
        context=7,
        block_size=3,
        hidden_size=8,
        epochs=2,
        tide=tide,
        **settings,
    )


@pytest.mark.parametrize(
    "options",
    [
        None,
        {},
        {"temporal_width_future": 0, "temporal_width_past": 0},
        _OPTIONS,
    ],
)
def test_plain_history(options, tmp_path):
    """Old and new encoders can train on a single target with no features."""
    data = _data().query("unique_id == 'A'")[["unique_id", "ds", "y"]]
    model = _recipe(options, calendar=False).fit(data)
    result = model.predict(data, horizon=4)
    assert len(result) == 4
    assert np.isfinite(result.prediction).all()
    path = tmp_path / "model.npz"
    model.save(path)
    restored = forecast.load_neural(path)
    assert restored.recipe == model.recipe
    pd.testing.assert_frame_equal(
        result, restored.predict(data, horizon=4), check_exact=True
    )


def _data():
    days = np.arange(24)
    table = pd.DataFrame(
        {
            "unique_id": "A",
            "ds": pd.date_range("2025-01-01", periods=24),
            "y": 5 + days % 8,
            "sale": days % 3,
            "stock": days + 2,
            "store": "north",
            "known_at": "2024-12-01",
        }
    )
    second = table.iloc[2:].assign(unique_id="B", store="south")
    return pd.concat([table, second.assign(y=second.y + 3)], ignore_index=True)


@pytest.mark.parametrize(
    "options",
    [_OPTIONS, {"temporal_width_future": 0, "temporal_width_past": 0}],
)
def test_trained_projections_and_embeddings(options, tmp_path):
    """Partial blocks, learned static embeddings and quantiles survive save."""
    data = _data()
    recipe = _recipe(
        options, static_embeddings={"store": 3}, likelihood="quantile"
    )
    model = recipe.fit(
        data, known=["sale"], past=["stock"], categorical=["store"]
    )
    future = model.future_frame(data, horizon=4).assign(
        sale=0, known_at="2024-12-01"
    )

    def samples(fitted):
        return fitted.predict_samples(
            data, horizon=4, future=future, num_samples=6, seed=44
        )

    expected = samples(model)
    path = tmp_path / "tide.npz"
    model.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe == recipe
    pd.testing.assert_frame_equal(expected, samples(loaded), check_exact=True)
    original = loaded.predict(data, horizon=4, future=future)
    altered = loaded.predict(data, horizon=4, future=future.assign(sale=2))
    assert np.isfinite(original.prediction).all()
    assert (original.prediction != altered.prediction).any()
    with pytest.raises(ValueError, match="known_at"):
        loaded.predict(
            data, horizon=4, future=future.assign(known_at="2025-01-25")
        )


def test_separate_gradient_paths():
    """A future past-only value cannot change forecasts, even by accident."""
    torch = pytest.importorskip("torch")
    module = importlib.import_module("falak_ml.forecast._neural_tide")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        network = module.TiDE(
            _recipe(_OPTIONS, calendar=False), 5, layout=(2, 1), original=5
        )
        history = torch.randn(8, 7, 6, requires_grad=True)
        future = torch.randn(8, 2, 5, requires_grad=True)
    assert network.past_cov_projection.dense[0].out_features == 9
    assert network.future_cov_projection.dense[0].out_features == 7
    assert network.encoders[0].dense[0].in_features == 7 * 4 + 10 * 4 + 1
    network(history, future).square().sum().backward()
    assert (history.grad.abs().sum(dim=(0, 1)) > 0).all()
    assert (future.grad[:, :, :2].abs().sum(dim=(0, 1)) > 0).all()
    assert not future.grad[:, :, 2:].any()
    assert network.past_cov_projection.dense[0].weight.grad.abs().sum() > 0
    assert network.future_cov_projection.dense[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "name, options, message",
    [
        ("gru", {}, "architecture"),
        ("tide", [], "mapping"),
        ("tide", {"wrong": 1}, "Unknown tide"),
        ("tide", {"use_layer_norm": 1}, "bool"),
        ("tide", {"temporal_width_future": False}, "temporal_width_future"),
        ("tide", {"temporal_width_past": -1}, "temporal_width_past"),
        ("tide", {"temporal_hidden_size_future": 0}, "temporal_hidden_size"),
        (
            "tide",
            {"temporal_width_past": 0, "temporal_hidden_size_past": 8},
            "nonzero",
        ),
    ],
)
def test_bad_controls(name, options, message):
    """Reject unused and ambiguous settings before training."""
    with pytest.raises(ValueError, match=message):
        forecast.neural(name, tide=options)


def test_darts_tide_reference():
    """Match Darts 0.48.1 output and sensitivities with fixed coefficients."""
    torch = pytest.importorskip("torch")
    module = importlib.import_module("falak_ml.forecast._neural_tide")
    options = dict(
        _OPTIONS,
        temporal_width_past=4,
        temporal_width_future=5,
        use_layer_norm=False,
    )
    recipe = _recipe(
        options,
        calendar=False,
        num_encoder_layers=2,
        num_decoder_layers=2,
        decoder_output_dim=3,
        temporal_decoder_hidden=6,
        dropout=0.0,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        network = module.TiDE(recipe, 5, layout=(2, 1), original=5)
        for parameter in network.parameters():
            values = torch.arange(parameter.numel()).reshape_as(parameter)
            parameter.copy_((values % 11 - 4) / 50)
    history = torch.arange(42, dtype=torch.float32).reshape(1, 7, 6) / 10
    future = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5) / 10
    output = network(history, future.requires_grad_())
    np.testing.assert_allclose(
        output.detach(), [[-0.13108049, -0.34266937, 0.63910544]], atol=1e-6
    )
    output.square().sum().backward()
    np.testing.assert_allclose(
        future.grad[0, :, :2],
        [
            [-0.00216952, -0.00291826],
            [-0.00562297, -0.00763250],
            [0.00988990, 0.01392468],
        ],
        atol=1e-6,
    )
