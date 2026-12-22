# SPDX-License-Identifier: SUL-1.0
"""Checks IBM PatchTST-FM R1 against offline reference forecasts."""

import json
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import patchtstfm


def _panel(n: int = 17, h: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2025", periods=n + h)
    frame = pd.concat(
        [
            pd.DataFrame({"unique_id": name, "ds": dates, "y": y})
            for name, y in [("a", np.cos(np.arange(len(dates)))), ("b", 1.0)]
        ]
    )
    return frame[frame.index < n], frame[frame.index >= n].drop(columns="y")


@pytest.fixture(name="checkpoint")
def _checkpoint(tmp_path: pathlib.Path) -> pathlib.Path:
    """Builds a tiny R1 network with reproducible local weights."""
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    config = dict(
        model_type="patchtst_fm",
        context_length=32,
        n_patch=8,
        n_layer=2,
        n_head=2,
        d_patch=4,
        d_model=8,
        num_quantile=9,
        pretrain_mask_cont=2,
        quantile_levels=[i / 10 for i in range(1, 10)],
    )
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shapes = {}
    for part, width in [("in_layer", 8), ("out_layer", 40)]:
        shapes[part + ".layer1"] = (8, 8)
        shapes[part + ".layer2"] = shapes[part + ".residual"] = (width, 8)
    for index in range(2):
        name = f"blocks.{index}."
        shapes[name + "norm1"] = shapes[name + "norm2"] = (8,)
        shapes[name + "attn.qkv"] = (24, 8)
        shapes[name + "attn.proj"] = (8, 8)
        shapes[name + "mlp.layers.0"] = (32, 8)
        shapes[name + "mlp.layers.4"] = (8, 32)
    state = {"backbone.pos_embed.embedding.weight": (8, 8)}
    for name, size in shapes.items():
        state[f"backbone.{name}.weight"] = size
        state[f"backbone.{name}.bias"] = (size[0],)
    rng = torch.Generator().manual_seed(2337)
    weights = {
        k: torch.randn(v, generator=rng) * 0.2 for k, v in sorted(state.items())
    }
    tensors.save_file(weights, tmp_path / "model.safetensors")
    return tmp_path


def test_reference(checkpoint: pathlib.Path) -> None:
    """Matches PatchTSTFMForPrediction from granite-tsfm 0.3.12."""
    history, future = _panel()
    point = patchtstfm.patchtstfm_model(checkpoint, batch_size=1)
    quantiles = patchtstfm.patchtstfm_quantiles(checkpoint)
    predicted = point(history, future.iloc[::-1], freq="D")
    pd.testing.assert_frame_equal(predicted[future.columns], future.iloc[::-1])
    np.testing.assert_allclose(
        predicted.prediction.iloc[::-1],
        [
            0.19457181,
            0.57282108,
            0.67139512,
            1.28768241,
            1.79679585,
            1.95016134,
        ],
        atol=2e-6,
    )
    actual = quantiles(history, future, freq="D")
    np.testing.assert_allclose(actual["quantile"], [0.1, 0.5, 0.9] * 6)
    np.testing.assert_allclose(
        actual.prediction.to_numpy().reshape(-1, 3),
        [
            [-0.05613577, 0.19377068, 0.43290451],
            [0.31287187, 0.54367399, 0.86974078],
            [0.38873824, 0.67478019, 0.94213033],
            [0.94449878, 1.28674603, 1.61378109],
            [1.44152987, 1.75724673, 2.20203447],
            [1.56158257, 1.95515549, 2.32255983],
        ],
        atol=2e-6,
    )


def test_cutoff(checkpoint: pathlib.Path) -> None:
    """Drops old history before normalization when the horizon grows."""
    history, future = _panel(28, 10)
    quantiles = patchtstfm.patchtstfm_quantiles(
        checkpoint, quantiles=(0.9, 0.1)
    )
    expected = quantiles(history, future, freq="D")
    np.testing.assert_allclose(expected["quantile"], [0.9, 0.1] * 20)
    changed = history.copy()
    changed.loc[changed.index < 6, "y"] = 1000.0
    pd.testing.assert_frame_equal(
        expected, quantiles(changed, future, freq="D")
    )
    with pytest.raises(ValueError, match="no context"):
        quantiles(*_panel(h=32), freq="D")


def test_invalid_inputs(checkpoint: pathlib.Path) -> None:
    """Rejects unsupported features, quantiles and damaged checkpoints."""
    history, future = _panel()
    with pytest.raises(ValueError, match="target history"):
        patchtstfm.patchtstfm_model(checkpoint)(
            history.assign(x=1), future.assign(x=1), freq="D"
        )
    with pytest.raises(ValueError, match="trained"):
        patchtstfm.patchtstfm_quantiles(checkpoint, quantiles=(0.13,))(
            history, future, freq="D"
        )
    file = checkpoint / "config.json"
    config = json.loads(file.read_text(encoding="utf-8"))
    for change in [
        {"n_layer": 3},
        {"d_model": 19},
        {"is_causal": True},
        {"quantile_levels": [0.1]},
    ]:
        file.write_text(json.dumps(config | change), encoding="utf-8")
        with pytest.raises(ValueError, match="PatchTST-FM"):
            patchtstfm.patchtstfm_model(checkpoint)(history, future, freq="D")


def test_full_memory(checkpoint: pathlib.Path) -> None:
    """A full device is reported as that and not as wrong weights."""
    network = patchtstfm._Transformer  # pylint: disable=protected-access
    run = network.run

    def limited(self, values: np.ndarray, *args) -> np.ndarray:
        """Has memory for one series at a time."""
        if len(values) > 1:
            raise RuntimeError("out of memory")
        return run(self, values, *args)

    with mock.patch.object(network, "run", limited):
        patchtstfm.patchtstfm_model(checkpoint, batch_size=1)(
            *_panel(), freq="D"
        )
        with pytest.raises(RuntimeError, match="out of memory"):
            patchtstfm.patchtstfm_model(checkpoint)(*_panel(), freq="D")


def test_options() -> None:
    """Validates factory arguments and reports the required install extra."""
    with pytest.raises(ValueError, match="batch_size"):
        patchtstfm.patchtstfm_model(batch_size=False)
    with mock.patch.object(
        patchtstfm.importlib, "import_module", side_effect=ImportError
    ):
        with pytest.raises(ImportError, match="patchtstfm"):
            patchtstfm.patchtstfm_model()(*_panel(), freq="D")
