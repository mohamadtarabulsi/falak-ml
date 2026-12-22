# SPDX-License-Identifier: SUL-1.0
"""Tests joint Chronos training and publication boundaries across series."""

import importlib
import json
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import adapt, chronos, panel
from tests import test_forecast_chronos_networks as cases

pytest.importorskip("chronos")
_TORCH = importlib.import_module("torch")
_WEIGHTS = importlib.import_module("safetensors.torch")


@pytest.mark.parametrize("family", ["2", "3"])
@pytest.mark.parametrize("rank", [None, 2])
def test_shared_cuts_and_reload(
    tmp_path: pathlib.Path, family: str, rank: int | None
) -> None:
    """One series has a late schedule, constraining the entire batch."""
    source = tmp_path / "base"
    history, future = cases.example_panel()
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(21)
        network = cases.tiny_network(family)
        network.save_pretrained(source)
    data = pd.concat([history, future.assign(y=-1.0)]).assign(
        known_at=history.ds.min()
    )
    dates = sorted(history.ds.unique())
    data.loc[data.unique_id == "b", "known_at"] = dates[-4]
    origin = future.ds.min()
    forward = type(network).forward
    updates = []

    def inspect(model, **kwargs):
        targets = kwargs["future_target"]
        features = kwargs["future_covariates"]
        # A batch of 9 rows allows two complete groups of four.
        assert kwargs["group_ids"].tolist() == [0] * 4 + [1] * 4
        assert kwargs["context"][::2, -1].tolist() == [23, 53] * 2
        assert targets[::2].tolist() == [[24, 25, 26], [54, 55, 56]] * 2
        assert _TORCH.isnan(targets[1::2]).all()
        assert _TORCH.isnan(features[::2]).all()
        np.testing.assert_allclose(
            features[1::2].numpy(), np.sin(targets[::2].numpy()), atol=1e-6
        )
        updates.append(len(targets))
        return forward(model, **kwargs)

    options = dict(
        cross_learning=True,
        lora_rank=rank,
        steps=2,
        batch_size=9,
        learning_rate=0.01,
    )
    with mock.patch.object(type(network), "forward", inspect):
        fitted = adapt.finetune_chronos(
            data,
            tmp_path / "fit",
            checkpoint=source,
            freq="MS",
            horizon=3,
            origin=origin,
            known=("price",),
            **options,
        )
    assert updates == [8, 8]
    before = _WEIGHTS.load_file(source / "model.safetensors")
    after = _WEIGHTS.load_file(fitted / "model.safetensors")
    assert any(not _TORCH.equal(v, after[k]) for k, v in before.items())
    info = json.loads((fitted / "falak_fit.json").read_text(encoding="utf-8"))
    assert info["cross_learning"] is True
    history, future = panel.prepare(data, freq="MS", known=["price"]).window(
        origin, 3, include_releases=True
    )
    fit = adapt.finetuned_chronos_model(source, covariates=True, **options)
    saved = chronos.chronos_model(
        fitted, covariates=True, cross_learning=True, batch_size=9
    )
    pd.testing.assert_frame_equal(
        fit(history, future, freq="MS"), saved(history, future, freq="MS")
    )


@pytest.mark.parametrize("family", ["2", "3"])
def test_unrestricted_cuts_are_synchronized(
    tmp_path: pathlib.Path, family: str
) -> None:
    """Target-only cross-learning must also sample common origins."""
    history, _ = cases.example_panel()
    source = tmp_path / "base"
    network = cases.tiny_network(family)
    network.save_pretrained(source)
    forward = type(network).forward
    updates = []

    def inspect(model, **kwargs):
        targets = kwargs["future_target"]
        starts = targets[::2, 0]
        assert kwargs["group_ids"].tolist() == [0, 0, 1, 1, 2, 2]
        assert starts.unique().numel() > 1
        assert _TORCH.equal(targets[1::2], targets[::2] + 30)
        assert _TORCH.isnan(kwargs["future_covariates"]).all()
        assert _TORCH.equal(kwargs["context"][:, -1], targets[:, 0] - 1)
        updates.append(len(targets))
        return forward(model, **kwargs)

    with mock.patch.object(type(network), "forward", inspect):
        adapt.finetune_chronos(
            history[["unique_id", "ds", "y"]],
            tmp_path / "fit",
            checkpoint=source,
            freq="MS",
            horizon=3,
            batch_size=6,
            cross_learning=True,
            steps=2,
        )
    assert updates == [6, 6]


@pytest.mark.parametrize("family", ["2", "3"])
@pytest.mark.parametrize("covariates", [False, True])
def test_peers_matter_only_with_several_series(
    tmp_path: pathlib.Path, family: str, covariates: bool
) -> None:
    """One series forecasts the same with and without sharing."""
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(23)
        cases.tiny_network(family).save_pretrained(tmp_path)
    history, future = cases.example_panel()
    history["y"] = np.random.default_rng(3).normal(size=len(history))
    alone, shared = (
        chronos.chronos_model(
            tmp_path, covariates=covariates, cross_learning=flag
        )
        for flag in (False, True)
    )
    both = [model(history, future, freq="MS") for model in (alone, shared)]
    assert (both[0]["prediction"] != both[1]["prediction"]).any()
    one = [rows[rows["unique_id"] == "b"] for rows in (history, future)]
    single = [model(*one, freq="MS") for model in (alone, shared)]
    pd.testing.assert_frame_equal(single[0], single[1])
