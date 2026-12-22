# SPDX-License-Identifier: SUL-1.0
"""Checks requests that a fine-tuning function refuses or cuts short."""

import itertools
import json
import math
import pathlib
import re
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _refine_training
from falak_ml.forecast import refine
from tests import test_forecast_refine as fixtures


def _data() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=20)
    return pd.DataFrame({"unique_id": "a", "ds": dates, "y": range(20)})


@pytest.mark.parametrize(
    "model, trainer",
    [
        ("amazon/chronos-2", "finetune_chronos"),
        ("Datadog/Toto-2.0-4m", "finetune_toto"),
    ],
)
def test_other_family(tmp_path: pathlib.Path, model: str, trainer: str) -> None:
    """Names the function that trains a published model of another family."""
    with pytest.raises(ValueError, match=f"{model} with {trainer}[.]"):
        refine.finetune_t0(
            _data(), tmp_path / "fit", horizon=1, checkpoint=model
        )


@pytest.mark.parametrize("value", [0, -1.0, True, math.nan, math.inf, "9"])
def test_invalid_time_limit(tmp_path: pathlib.Path, value) -> None:
    with pytest.raises(ValueError, match="time_limit"):
        refine.finetune_t0(
            _data(), tmp_path / "fit", horizon=1, time_limit=value
        )


@pytest.mark.parametrize("windows", [0, 1])
def test_time_limit(tmp_path: pathlib.Path, monkeypatch, windows) -> None:
    """Stops after the update that passes the limit and scores it."""
    source = getattr(fixtures, "_source")("patchtstfm", tmp_path)
    clock = types.SimpleNamespace(monotonic=itertools.count().__next__)
    monkeypatch.setattr(_refine_training, "time", clock)
    fit = refine.finetune_patchtstfm(
        _data(),
        tmp_path / "fit",
        checkpoint=source,
        horizon=2,
        steps=50,
        time_limit=2.5,
        validation_windows=windows,
    )
    record = json.loads((fit / "falak_fit.json").read_text(encoding="utf-8"))
    assert (record["steps"], record["time_limit"]) == (50, 2.5)
    assert len(record["losses"]) == 3
    if windows:
        assert record["validation"]["steps"] == [0, 3]


@pytest.mark.parametrize(
    "family, head",
    [("patchtstfm", "backbone.out_layer.*"), ("t0", "decoder.*")],
)
def test_name_patterns(tmp_path: pathlib.Path, family: str, head: str) -> None:
    """Patterns for the output layers give the same fit as scope="head"."""
    tensors = pytest.importorskip("safetensors.numpy")
    source = getattr(fixtures, "_source")(family, tmp_path)
    train = getattr(refine, f"finetune_{family}")

    def fit(name, scope):
        path = train(
            _data(),
            tmp_path / name,
            checkpoint=source,
            horizon=2,
            steps=2,
            scope=scope,
        )
        return tensors.load_file(path / "weights/model.safetensors")

    original = tensors.load_file(source / "model.safetensors")
    expected = fit("head", "head")
    chosen = fit("chosen", {"unfreeze": [head]})
    others = fit("others", {"freeze": [head]})
    prefix = head.removesuffix("*")
    for name, value in original.items():
        np.testing.assert_array_equal(chosen[name], expected[name])
        if name.startswith(prefix):
            np.testing.assert_array_equal(others[name], value)
    assert any((others[name] != original[name]).any() for name in others)


def test_saved_names(tmp_path: pathlib.Path) -> None:
    """Every name in a TimesFM fit trains that tensor and no other."""
    tensors = pytest.importorskip("safetensors.numpy")
    source = getattr(fixtures, "_source")("timesfm", tmp_path)
    original = tensors.load_file(source / "model.safetensors")
    names = [name for name in original if ".layers.0.mlp." in name]
    assert len(names) == 2
    for i, name in enumerate(names):
        fit = refine.finetune_timesfm(
            _data(),
            tmp_path / str(i),
            checkpoint=source,
            horizon=2,
            steps=1,
            scope={"unfreeze": [name]},
        )
        weights = tensors.load_file(fit / "weights/model.safetensors")
        assert weights.keys() == original.keys()
        changed = [k for k, v in weights.items() if (v != original[k]).any()]
        assert changed == [name]


@pytest.mark.parametrize(
    "scope, message",
    [
        (["decoder.*"], "unfreeze"),
        ({"unfreeze": ["decode.*"]}, "No parameter matched 'decode.*'"),
        ({"unfreeze": ["decoder"]}, "closest names are decoder."),
        ({"freeze": ["*"]}, "At least one parameter"),
    ],
)
def test_invalid_patterns(tmp_path: pathlib.Path, scope, message) -> None:
    source = getattr(fixtures, "_source")("t0", tmp_path)
    with pytest.raises(ValueError, match=re.escape(message)):
        refine.finetune_t0(
            _data(),
            tmp_path / "fit",
            checkpoint=source,
            horizon=2,
            scope=scope,
        )


@pytest.mark.parametrize("family, rate", [("t0", 1e-5), ("patchtstfm", 1e-4)])
def test_default_rate(tmp_path: pathlib.Path, family: str, rate: float) -> None:
    """T0 trains at a lower rate unless the user chooses another."""
    pytest.importorskip("torch")
    source = getattr(fixtures, "_source")(family, tmp_path)
    train = getattr(refine, f"finetune_{family}")
    rates = []
    for name, options in (("usual", {}), ("own", {"learning_rate": 0.01})):
        fit = train(
            _data(), tmp_path / name, horizon=4, checkpoint=source, **options
        )
        record = json.loads((fit / "falak_fit.json").read_text("utf-8"))
        rates.append(record["learning_rate"])
    assert rates == [rate, 0.01]
