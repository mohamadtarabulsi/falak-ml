# SPDX-License-Identifier: SUL-1.0
"""Checks projection updates and ordinary checkpoint reloads for Chronos."""

import importlib
import json
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _chronos_lora
from falak_ml.forecast import _chronos_source
from falak_ml.forecast import adapt
from falak_ml.forecast import chronos
from falak_ml.forecast import panel
from tests import test_forecast_chronos_networks as cases

_TORCH = importlib.import_module("torch")
_PROVIDER = pytest.importorskip("chronos")
_WEIGHTS = importlib.import_module("safetensors.torch")


@pytest.mark.parametrize("family", ["t5", "bolt", "2", "3"])
def test_merged_checkpoint(tmp_path: pathlib.Path, family: str) -> None:
    """Compares the tuned split projections with a normal provider reload."""
    source = tmp_path / "base"
    history, future = cases.example_panel()
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(21)
        cases.tiny_network(family).save_pretrained(source)
    initial = _WEIGHTS.load_file(source / "model.safetensors")
    loaded = _chronos_source.load(_PROVIDER, source, None, "cpu")
    attach = _chronos_lora.attach
    predictions = []

    def capture(torch, network, rank):
        merge = attach(torch, network, rank)

        def inspect_then_merge():
            with mock.patch.object(
                _PROVIDER.BaseChronosPipeline,
                "from_pretrained",
                return_value=loaded[1],
            ):
                predictions.append(
                    cases.provider_prediction(source, family, history, future)
                )
            merge()

        return inspect_then_merge

    with (
        mock.patch.object(_chronos_source, "load", return_value=loaded),
        mock.patch.object(_chronos_lora, "attach", capture),
    ):
        fitted = adapt.finetune_chronos(
            history,
            tmp_path / "fitted",
            checkpoint=source,
            freq="MS",
            horizon=3,
            lora_rank=2,
            learning_rate=0.01,
            steps=3,
            batch_size=4,
        )
    reloaded = cases.provider_prediction(fitted, family, history, future)
    # The two float32 products round differently after merging. Quantiles
    # near zero still carry rounding error at the original target scale.
    np.testing.assert_allclose(
        reloaded, predictions[0], atol=1e-6 * history.y.abs().max(), rtol=1e-5
    )
    assert np.isfinite(reloaded).all()
    final = _WEIGHTS.load_file(fitted / "model.safetensors")
    assert final.keys() == initial.keys()
    changed = {
        key for key in initial if not _TORCH.equal(initial[key], final[key])
    }
    assert {name.split(".")[-2] for name in changed} == {"q", "v"}
    assert all(name.endswith(".weight") for name in changed)
    original = _WEIGHTS.load_file(source / "model.safetensors")
    for name, value in initial.items():
        assert _TORCH.equal(original[name], value)
    manifest = json.loads((fitted / "falak_fit.json").read_text("utf-8"))
    assert manifest["lora_rank"] == 2


@pytest.mark.parametrize("known", [(), ("price",)])
def test_losses_of_both_trainers(tmp_path: pathlib.Path, known) -> None:
    """Amazon's trainer reports the same loss for the same first window."""
    source = tmp_path / "base"
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(21)
        cases.tiny_network("2").save_pretrained(source)
    # Twice the horizon leaves one window, so both trainers start with it.
    history, future = cases.example_panel()
    history = history[history["unique_id"] == "a"].tail(6)
    data = pd.concat([history, future.head(3).assign(y=-1.0)])
    data["known_at"] = data["ds"].min()
    losses = []
    for rank in (None, 1):
        fitted = adapt.finetune_chronos(
            data if known else data.drop(columns=["price", "known_at"]),
            tmp_path / f"rank-{rank}",
            checkpoint=source,
            freq="MS",
            horizon=3,
            origin=future["ds"].min(),
            known=known,
            lora_rank=rank,
            learning_rate=0.01,
            steps=3,
            batch_size=2,
        )
        record = json.loads((fitted / "falak_fit.json").read_text("utf-8"))
        losses.append(record["losses"])
    assert len(losses[0]) == len(losses[1]) == 3
    assert losses[0][0] == pytest.approx(losses[1][0], rel=1e-5)
    assert losses[0][2] < losses[0][0]


@pytest.mark.parametrize("rank", [True, 0, -2, 1.5])
def test_invalid_rank(rank) -> None:
    """Rejects invalid rank at forecast configuration time."""
    with pytest.raises(ValueError, match="lora_rank"):
        adapt.finetuned_chronos_model(lora_rank=rank)


def test_invalid_target() -> None:
    """Requires projections whose update saves training parameters."""
    torch = _TORCH
    with pytest.raises(ValueError, match="no query"):
        _chronos_lora.attach(torch, torch.nn.Linear(8, 8), 1)
    network = cases.tiny_network("t5")
    with pytest.raises(ValueError, match="smaller"):
        _chronos_lora.attach(torch, network, 32)
    assert all(p.requires_grad for p in network.parameters())


@pytest.mark.parametrize("family", ["2", "3"])
def test_grouped_refit(tmp_path, family) -> None:
    """Compares low-rank refits and a saved model on known prices."""
    source = tmp_path / "base"
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(11)
        cases.tiny_network(family).save_pretrained(source)
    history, future = cases.example_panel()
    data = pd.concat([history, future.assign(y=-1.0)]).assign(
        known_at=history.ds.min()
    )
    origin = future.ds.min()
    options = dict(lora_rank=2, steps=2, batch_size=4, learning_rate=0.01)
    fitted = adapt.finetune_chronos(
        data,
        tmp_path / "fitted",
        checkpoint=source,
        freq="MS",
        horizon=3,
        origin=origin,
        known=["price"],
        **options,
    )
    history, future = panel.prepare(data, freq="MS", known=["price"]).window(
        origin, 3, include_releases=True
    )
    fit = adapt.finetuned_chronos_model(source, covariates=True, **options)
    saved = chronos.chronos_model(fitted, covariates=True)
    pd.testing.assert_frame_equal(
        fit(history, future, freq="MS"), saved(history, future, freq="MS")
    )


def test_freezes_base_parameters() -> None:
    """The initial low-rank update is zero and only the factors can train."""
    network = cases.tiny_network("t5")
    original = list(network.parameters())
    layers = {
        key: module
        for key, module in network.named_modules()
        if key.endswith((".q", ".v"))
    }
    merge = _chronos_lora.attach(_TORCH, network, 1)
    assert all(not p.requires_grad for p in original)
    trainable = [p for p in network.parameters() if p.requires_grad]
    assert len(trainable) == 2 * len(layers)
    for key, layer in layers.items():
        inputs = _TORCH.ones(1, layer.in_features)
        assert _TORCH.equal(network.get_submodule(key)(inputs), layer(inputs))
    merge()
    assert all(network.get_submodule(k) is v for k, v in layers.items())
