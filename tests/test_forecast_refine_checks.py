# SPDX-License-Identifier: SUL-1.0
"""Checks requests that a fine-tuning function refuses or cuts short."""

import itertools
import json
import math
import pathlib
import types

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
