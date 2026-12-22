# SPDX-License-Identifier: SUL-1.0
"""Fits the same weights whatever the unit of each series."""

import math
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _refine_heads
from falak_ml.forecast import refine
from tests import test_forecast_refine_validation as fixtures


def _data(unit: float) -> pd.DataFrame:
    """Two similar series, one of them recorded in another unit."""
    days = np.arange(60)
    noise = np.random.default_rng(3).normal(size=(2, 60))
    waves = [50 + 9 * np.sin(days / 3) + noise[0], 80 + days / 4 + noise[1]]
    # Next to these values, the constants in the networks' scalers vanish.
    unit, waves = np.array([1, unit]) * 256, np.array(waves)
    dates = pd.date_range("2025-01-01", periods=60)
    return pd.concat(
        pd.DataFrame({"unique_id": name, "ds": dates, "y": values})
        for name, values in zip("ab", unit[:, None] * waves)
    )


@pytest.mark.parametrize("family", fixtures.FAMILIES)
def test_unit_of_one_series(tmp_path: pathlib.Path, family: str) -> None:
    """Recording one series in another unit does not change the fit."""
    pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    options, original = fixtures.tiny_checkpoint(family, tmp_path)
    weights = []
    for unit in (1, 1024):
        fit = getattr(refine, f"finetune_{family}")(
            _data(unit),
            tmp_path / str(unit),
            **options,
            horizon=4,
            context_length=8,
            steps=3,
            learning_rate=0.001,
        )
        file = fit / "weights/model.safetensors"
        weights.append(tensors.load_file(file))

    def distance(one, two):
        parts = [(one[k] - two[k]).square().sum().item() for k in one]
        return math.sqrt(math.fsum(parts))

    moved = distance(weights[0], original)
    assert moved > 0
    assert distance(weights[0], weights[1]) < 0.01 * moved


def test_relative_pinball() -> None:
    """Matches the loss by hand, also after an ordinary constant history."""
    torch = pytest.importorskip("torch")
    x = torch.tensor([[1.0, 3.0], [-5.0, -5.0], [0.0, 0.0]])
    y = torch.tensor([[6.0], [0.0], [2.0]])
    prediction = torch.tensor([[[2.0]], [[-5.0]], [[1.0]]])
    levels = torch.tensor([0.9])
    loss = _refine_heads.relative_pinball(x, prediction, y, levels)
    # The spreads are 1, then the level 5 and then 1 without any level.
    assert loss.item() == pytest.approx(0.9 * (4 + 5 / 5 + 1) / 3)
