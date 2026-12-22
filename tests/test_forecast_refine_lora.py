# SPDX-License-Identifier: SUL-1.0
"""Checks low-rank parameter updates, restoration and failure modes."""

import pathlib

import numpy as np
import pytest

from falak_ml.forecast import _refine_heads
from falak_ml.forecast import _refine_lora
from falak_ml.forecast import refine
from tests import test_forecast_refine as fixtures


@pytest.mark.parametrize("rank", [True, False, 0, -1, 1.5, "4"])
def test_invalid_rank(tmp_path: pathlib.Path, rank):
    with pytest.raises(ValueError, match="lora_rank"):
        refine.finetune_patchtstfm(
            getattr(fixtures, "_data")(),
            tmp_path / "fit",
            horizon=3,
            lora_rank=rank,
        )
    assert not (tmp_path / "fit").exists()


def test_oversized_rank(tmp_path: pathlib.Path):
    pytest.importorskip("torch")
    source = getattr(fixtures, "_source")("patchtstfm", tmp_path)
    with pytest.raises(ValueError, match="smaller lora_rank"):
        refine.finetune_patchtstfm(
            getattr(fixtures, "_data")(),
            tmp_path / "fit",
            horizon=3,
            lora_rank=np.int64(100),
            checkpoint=source,
        )
    assert not (tmp_path / "fit").exists()


@pytest.mark.parametrize("backend", ["dictionary", "module"])
def test_merge_and_initialization(backend):
    """Uses a direct weight read, as some provider kernels bypass forward."""
    torch = pytest.importorskip("torch")
    network = torch.nn.Sequential(torch.nn.Linear(6, 8))
    weights = network.state_dict(keep_vars=True)

    def predict(x):
        weight = (
            network[0].weight if backend == "module" else weights["0.weight"]
        )
        return x @ weight.T + weights["0.bias"]

    module = network if backend == "module" else None
    head = _refine_heads.Head(torch, weights, predict, module=module)
    x = torch.arange(6, dtype=torch.float32)
    baseline = predict(x).detach()
    initial_rng = torch.random.get_rng_state()
    adapted, merge = _refine_lora.attach(head, 1, 17)
    assert torch.equal(initial_rng, torch.random.get_rng_state())
    assert not head.parameters
    assert len(adapted.parameters) == 2
    assert torch.equal(adapted.loss(x), baseline)
    with torch.no_grad():
        for parameter in adapted.parameters:
            parameter.fill_(0.5)
    expected = adapted.loss(x).detach()
    torch.testing.assert_close(expected, baseline + 0.25 * x.sum())
    merge()
    torch.testing.assert_close(predict(x), expected)
    assert set(network.state_dict()) == {"0.weight", "0.bias"}


def test_nonfinite_merge():
    torch = pytest.importorskip("torch")
    weights = {"layer.weight": torch.zeros(8, 8, requires_grad=True)}
    head = _refine_heads.Head(torch, weights, lambda: None)
    adapted, merge = _refine_lora.attach(head, 1, 17)
    with torch.no_grad():
        for parameter in adapted.parameters:
            parameter.fill_(1e28)
    with pytest.raises(ValueError, match="Non-finite weights"):
        merge()
