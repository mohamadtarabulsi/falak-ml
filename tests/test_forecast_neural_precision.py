# SPDX-License-Identifier: SUL-1.0
"""Networks can compute their layers in 16 bits and keep 32-bit weights."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_steps
from falak_ml.forecast import neural
from falak_ml.forecast.neural import load_neural


def _data():
    size = 60
    noise = np.random.default_rng(4).normal(scale=0.1, size=size)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=size),
            "y": 5 + np.sin(np.arange(size) / 7 * 2 * np.pi) + noise,
        }
    )


def _recipe(**options):
    return neural(
        "mlp",
        context=7,
        block_size=2,
        hidden_size=8,
        epochs=2,
        seed=3,
        **options,
    )


@pytest.fixture(name="types")
def fixture_types():
    """Collects the types of layer results while a gradient is wanted."""
    seen = set()

    def note(module, inputs, output):
        del module, inputs
        if torch.is_grad_enabled() and isinstance(output, torch.Tensor):
            seen.add(output.dtype)

    handle = torch.nn.modules.module.register_module_forward_hook(note)
    with handle:
        yield seen


def test_layers_train_in_16_bits(types, tmp_path):
    """The weights, the forecasts and the saved model keep their types."""
    model = _recipe(mixed_precision=True).fit(_data())
    assert torch.bfloat16 in types
    # pylint: disable-next=protected-access
    assert {p.dtype for p in model._network.parameters()} == {torch.float32}
    model.save(tmp_path / "model")
    loaded = load_neural(tmp_path / "model")
    assert loaded.recipe.mixed_precision
    pd.testing.assert_frame_equal(
        loaded.predict(_data(), horizon=2), model.predict(_data(), horizon=2)
    )


def test_full_precision_is_the_default(types):
    """Earlier files and training checkpoints stay valid."""
    _recipe().fit(_data())
    assert types == {torch.float32}
    assert "mixed_precision" not in _neural_custom.metadata(_recipe())


def test_the_loss_stays_close():
    """Rounding changes the training error only slightly."""
    losses = [
        _recipe(mixed_precision=flag).fit(_data()).training.train_loss
        for flag in (False, True)
    ]
    assert losses[0] != losses[1]
    np.testing.assert_allclose(losses[1], losses[0], rtol=0.02)


def test_unsupported_requests(monkeypatch):
    """Reports a wrong value, and a GPU that cannot do this."""
    with pytest.raises(ValueError, match="mixed_precision must be a boolean"):
        neural("mlp", mixed_precision="yes")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    recipe = _recipe(mixed_precision=True)
    with pytest.raises(ValueError, match="Omit mixed_precision"):
        _neural_steps.arithmetic(recipe, "cuda")
