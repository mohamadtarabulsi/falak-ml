# SPDX-License-Identifier: SUL-1.0
"""Compares T0 forecasts with a small offline model from its publisher."""

import json
import pathlib
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import t0


def _panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds related targets, two known variables and five forecast steps."""
    time = np.arange(22)
    dates = pd.date_range("2024", periods=len(time))
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(["A", "B"], len(time)),
            "ds": np.tile(dates, 2),
            "offer": np.concatenate([time % 7, time % 3]),
            "price": np.concatenate([time, np.cos(time)]),
        }
    )
    past = frame.ds < dates[17]
    history = frame[past].assign(y=lambda data: np.sin(data.index / 2))
    return history, frame[~past]


@pytest.fixture(name="checkpoint")
def _checkpoint(tmp_path: pathlib.Path) -> tuple[pathlib.Path, Any]:
    return offline_model(tmp_path)


def offline_model(tmp_path: pathlib.Path) -> tuple[pathlib.Path, Any]:
    """Saves fresh weights without fetching anything from the Hub."""
    provider = pytest.importorskip("t0.torch")
    tensors = pytest.importorskip("safetensors.torch")
    torch = pytest.importorskip("torch")
    config = dict(
        embed_dim=32,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=64,
        patch_size=4,
        group_every_n=2,
        dropout=0.0,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = provider.T0Forecaster(**config).eval()
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors.save_file(model.state_dict(), tmp_path / "model.safetensors")
    return tmp_path, model


@pytest.mark.parametrize("joint", [True, False])
def test_known(checkpoint: tuple[pathlib.Path, Any], joint: bool) -> None:
    """Matches the provider with interpolated levels and permuted rows."""
    folder, model = checkpoint
    history, future = _panel()
    targets = history.y.to_numpy().reshape(2, 17)
    ordered = pd.concat([history, future]).sort_index()
    known = ordered[["offer", "price"]].to_numpy().reshape(2, 22, 2)
    known = known.transpose(0, 2, 1)
    expected = model.predict(
        targets[None] if joint else targets,
        horizon=5,
        quantile_levels=[0.2, 0.5, 0.9],
        future_covariates=known.reshape(1, 4, 22) if joint else known,
    ).quantiles.numpy()
    predict = t0.t0_quantiles(folder, quantiles=(0.9, 0.2, 0.5), joint=joint)
    output = predict(history.iloc[::-1], future.iloc[::-1], freq="D")
    assert (
        output.unique_id.tolist()
        == future.unique_id.iloc[::-1].repeat(3).tolist()
    )
    assert output.ds.tolist() == future.ds.iloc[::-1].repeat(3).tolist()
    assert output["quantile"].tolist() == [0.9, 0.2, 0.5] * len(future)
    np.testing.assert_allclose(
        output.prediction.to_numpy().reshape(-1, 3),
        expected.reshape(-1, 3)[::-1, [2, 0, 1]],
    )


def test_independent_batches(checkpoint: tuple[pathlib.Path, Any]) -> None:
    """Each univariate request ignores arbitrary changes in another series."""
    folder, model = checkpoint
    history, future = [
        data.drop(columns=["offer", "price"]) for data in _panel()
    ]
    predict = t0.t0_model(folder, batch_size=1)
    expected = model.predict(
        history.y.to_numpy()[:17], horizon=5, quantile_levels=[0.5]
    ).quantiles.numpy()
    original = predict(history, future, freq="D")
    assert original.columns.tolist() == ["unique_id", "ds", "prediction"]
    assert original.index.equals(future.index)
    np.testing.assert_allclose(original.prediction.iloc[:5], expected.ravel())
    history.loc[history.unique_id == "B", "y"] = 900
    result = predict(history, future, freq="D")
    pd.testing.assert_frame_equal(original.head(), result.head())


def test_validation() -> None:
    """Invalid arguments and future labels fail before model download."""
    with pytest.raises(ValueError, match="batch_size"):
        t0.t0_model(batch_size=False)
    with pytest.raises(ValueError, match="boolean"):
        t0.t0_model(joint="false")
    with pytest.raises(ValueError, match="40-character"):
        t0.t0_quantiles(revision="latest")
    history, future = _panel()
    with pytest.raises(ValueError, match="Only history"):
        t0.t0_model()(history, future.assign(y=1), freq="D")
    with mock.patch.object(
        t0.importlib, "import_module", side_effect=ImportError
    ):
        with pytest.raises(ImportError, match="Install"):
            t0.t0_model()(history, future, freq="D")
