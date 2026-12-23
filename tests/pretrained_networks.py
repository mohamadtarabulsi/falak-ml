# SPDX-License-Identifier: SUL-1.0
"""Runs small random networks of pretrained families with and without Falak."""

from collections import abc
import functools
import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import chronos
from falak_ml.forecast import t0
from falak_ml.forecast import timesfm3
from falak_ml.forecast import tirex
from tests import test_forecast_chronos_networks
from tests import test_forecast_t0
from tests import test_forecast_timesfm3
from tests import test_forecast_tirex

# Builds Falak's model for the same weights. "inputs" says if any are declared.
Factory = abc.Callable[..., abc.Callable[..., pd.DataFrame]]
# Medians of one series, given its target with optional past and known inputs.
Reference = abc.Callable[..., np.ndarray]


def _factory(model: abc.Callable, folder: pathlib.Path) -> Factory:
    """Wraps a model that reads any declared inputs without an option."""

    def factory(joint: bool = False, inputs: bool = True):
        del inputs
        return model(folder, joint=joint)

    return factory


def _t0(folder: pathlib.Path) -> tuple[Reference, Factory]:
    _, network = test_forecast_t0.offline_model(folder)

    def reference(target: np.ndarray, horizon: int, past=None, known=None):
        rows = np.vstack([target] + ([] if past is None else [past]))
        future = None if known is None else known[None]
        result = network.predict(
            rows[None], horizon, [0.5], future_covariates=future
        )
        return result.quantiles.numpy()[0, 0, :, 0]

    return reference, _factory(t0.t0_model, folder)


def _tirex2(folder: pathlib.Path) -> tuple[Reference, Factory]:
    provider = pytest.importorskip("tirex2")
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    config = test_forecast_tirex.second_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        network = provider.TiRex2(**config, device="cpu")
        test_forecast_tirex.initialize(torch, network)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors.save_file(network.state_dict(), folder / "model.safetensors")
    network = provider.load_model(folder, device="cpu")

    def reference(target: np.ndarray, horizon: int, past=None, known=None):
        rows: list[Any] = [
            None if row is None else torch.tensor(row, dtype=torch.float32)
            for row in (target[None], past, known)
        ]
        result = network.forecast(
            [provider.TimeseriesType(*rows)],
            prediction_length=horizon,
            output_type="numpy",
        )
        return result[0][0, 1]

    return reference, _factory(tirex.tirex2_model, folder)


def _timesfm3(folder: pathlib.Path) -> tuple[Reference, Factory]:
    provider = pytest.importorskip("timesfm3")
    test_forecast_timesfm3.offline_model(folder)
    network = provider.TimesFM3Forecaster.from_pretrained(
        str(folder), device="cpu", local_files_only=True
    )

    def reference(target: np.ndarray, horizon: int, past=None, known=None):
        result = network.predict(
            target,
            horizon,
            past_only_covariates=past,
            past_future_covariates=known,
            return_quantiles=True,
        )
        return result.quantiles[:, 4]

    # The random weights are ours, but Falak can't tell them from Google's.
    licensed = functools.partial(
        timesfm3.timesfm3_model, acknowledge_license=True
    )
    return reference, _factory(licensed, folder)


def _chronos(family: str, folder: pathlib.Path) -> tuple[Reference, Factory]:
    provider = pytest.importorskip("chronos")
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(46)
        network = test_forecast_chronos_networks.tiny_network(family)
    network.save_pretrained(folder)
    pipeline = provider.BaseChronosPipeline.from_pretrained(folder)

    def reference(target: np.ndarray, horizon: int, past=None, known=None):
        item = {"target": target}
        if known is not None:
            item["future_covariates"] = {"known": known[0, -horizon:]}
            item["past_covariates"] = {"known": known[0, :-horizon]}
        if past is not None:
            item.setdefault("past_covariates", {})["past"] = past[0]
        options = {"trend_differencing": True} if family == "3" else {}
        result, _ = pipeline.predict_quantiles(
            [item],
            prediction_length=horizon,
            quantile_levels=[0.5],
            unrolled_quantiles=[0.1, 0.5, 0.9],
            **options,
        )
        return result[0][0, :, 0].numpy()

    def factory(joint: bool = False, inputs: bool = True):
        return chronos.chronos_model(
            folder, cross_learning=joint, covariates=inputs
        )

    return reference, factory


_BUILD = {
    "chronos-2": functools.partial(_chronos, "2"),
    "chronos-3": functools.partial(_chronos, "3"),
    "t0": _t0,
    "tirex2": _tirex2,
    "timesfm3": _timesfm3,
}


@functools.cache
def build(name: str, folder: pathlib.Path) -> tuple[Reference, Factory]:
    """Returns the authors' own call for one series and Falak's factory."""
    folder.mkdir()
    return _BUILD[name](folder)
