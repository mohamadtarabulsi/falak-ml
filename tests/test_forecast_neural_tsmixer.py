# SPDX-License-Identifier: SUL-1.0
"""Checks TSMixer conditioning, release guards and archive compatibility."""

import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _recipe(conditional, **settings):
    pytest.importorskip("torch")
    return forecast.neural(
        "tsmixer",
        context=7,
        block_size=3,
        hidden_size=8,
        epochs=2,
        conditional=conditional,
        **settings,
    )


@pytest.mark.parametrize("options", [False, True])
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


@pytest.mark.parametrize("law", ["quantile", "gaussian", None])
def test_trained_projections_and_embeddings(law, tmp_path):
    """Partial blocks, learned static embeddings and quantiles survive save."""
    data = _data()
    recipe = _recipe(
        True,
        static_embeddings={"store": 3},
        likelihood=law,
        dropout=0.2 if law is None else 0,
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
    path = tmp_path / "tsmixer.npz"
    model.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe == recipe
    pd.testing.assert_frame_equal(expected, samples(loaded), check_exact=True)
    original = loaded.predict(data, horizon=4, future=future)
    changed = future.copy()
    changed.loc[changed.ds == "2025-01-27", "sale"] = 2
    altered = loaded.predict(data, horizon=4, future=changed)
    assert np.isfinite(original.prediction).all()
    first = original.ds == "2025-01-25"
    assert first.any()
    assert (original.prediction[first] != altered.prediction[first]).all()
    with pytest.raises(ValueError, match="known_at"):
        loaded.predict(
            data, horizon=4, future=future.assign(known_at="2025-01-25")
        )


@pytest.mark.parametrize(
    "name, conditional, message",
    [("tsmixer", 1, "bool"), ("gru", True, "requires tsmixer")],
)
def test_switch(name, conditional, message):
    """Catches mistakes before any training or loading."""
    with pytest.raises(ValueError, match=message):
        forecast.neural(name, conditional=conditional)


@pytest.mark.parametrize(
    "before, expected, gradient",
    [
        (
            True,
            [-0.04142842, -0.04153757, -0.04081256],
            [[1.80532, 1.91337], [1.60862, 1.79768], [1.70310, 1.88973]],
        ),
        (
            False,
            [-0.06634773, -0.07826276, -0.09298339],
            [[0.18982, 0.12401], [0.28819, 0.29347], [-0.14659, -0.26365]],
        ),
    ],
)
def test_darts_reference(before, expected, gradient):
    """Checks Darts 0.48.1 _TSMixerModule outputs and input derivatives."""
    torch = pytest.importorskip("torch")
    module = importlib.import_module("falak_ml.forecast._neural_tsmixer")
    recipe = _recipe(
        True, calendar=False, normalize_before=before, num_blocks=2, ff_size=7
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        network = module.ConditionalMixer(recipe, 5, layout=(2, 1), original=5)
        for parameter in network.parameters():
            values = torch.arange(parameter.numel()).reshape_as(parameter)
            parameter.copy_((values % 11 - 4) / 50)
    history = torch.arange(42, dtype=torch.float32).reshape(1, 7, 6) / 10
    future = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5) / 10
    output = network(history.requires_grad_(), future.requires_grad_())
    np.testing.assert_allclose(output.detach()[0], expected, atol=1e-6)
    output.square().sum().backward()
    np.testing.assert_allclose(future.grad[0, :, :2] * 1e5, gradient, atol=2e-5)
    assert (history.grad.abs().sum(dim=(0, 1)) > 0).all()
    assert not future.grad[:, :, 2:].any()
