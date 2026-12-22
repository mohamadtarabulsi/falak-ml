# SPDX-License-Identifier: SUL-1.0
"""Compares both TiRex adapters to offline provider inference."""

import hashlib
import json
import pathlib
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import refine
from falak_ml.forecast import tirex


def initialize(torch: Any, network: Any) -> None:
    """Fills parameters that the provider reserves for checkpoint loading."""
    # Seeding alone leaves some recurrent weights allocated with torch.empty.
    for parameter in network.parameters():
        torch.nn.init.uniform_(parameter, -0.1, 0.1)


def _data(known: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Creates an aligned history and deliberately reversed future keys."""
    days = np.arange(103)
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": pd.date_range("2025", periods=len(days)),
                    "y": i + np.sin(days * (i + 1)),
                    "price": days + i,
                }
            )
            for i, name in enumerate(("a", "b"))
        ]
    )
    if not known:
        frame = frame.drop(columns="price")
    future = frame.index >= 96
    return frame[~future], frame[future].drop(columns="y").iloc[::-1]


@pytest.mark.parametrize("version", [1, 2])
def test_dependencies(version: int) -> None:
    """Rejects future labels before loading and names missing dependencies."""
    if version == 1:
        model = tirex.tirex_model(acknowledge_license=True)
    else:
        model = tirex.tirex2_model()
    history, future = _data()
    with pytest.raises(ValueError, match="Only history"):
        model(history, future.assign(y=1), freq="D")
    with mock.patch("importlib.import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match="falak-ml"):
            model(history, future, freq="D")
    with mock.patch("importlib.import_module") as package:
        package.return_value.cuda.is_available.return_value = False
        with pytest.raises(ValueError, match="CUDA"):
            tirex.tirex2_model(device="cuda")(history, future, freq="D")


def test_validation() -> None:
    """Validates acknowledgments, versions and query options offline."""
    with pytest.raises(ValueError, match="acknowledge_license"):
        tirex.tirex_model(acknowledge_license=1)
    with pytest.raises(ValueError, match="SHA-256"):
        tirex.tirex_model(acknowledge_license=True, sha256="x")
    with pytest.raises(ValueError, match="joint"):
        tirex.tirex2_model(joint=1)
    with pytest.raises(ValueError, match="commit"):
        tirex.tirex2_quantiles(revision="main")


def _original(tmp_path: pathlib.Path) -> tuple[Any, dict, pathlib.Path, Any]:
    """Builds a complete offline TiRex checkpoint with a known digest."""
    provider = pytest.importorskip("tirex")
    torch = pytest.importorskip("torch")
    params = dict(
        model_config=dict(
            input_patch_size=8,
            output_patch_size=8,
            quantiles=[0.1, 0.5, 0.9],
            block_kwargs=dict(num_blocks=1, num_heads=2, embedding_dim=16),
            input_ff_dim=32,
        ),
        train_ctx_len=128,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        network = provider.TiRexZero("torch", **params).eval()
        initialize(torch, network)
    path = tmp_path / "model.ckpt"
    torch.save(
        {"hyper_parameters": params, "state_dict": network.state_dict()}, path
    )
    opts = {
        "checkpoint": tmp_path,
        "acknowledge_license": True,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return network, opts, path, torch


def test_original(tmp_path: pathlib.Path) -> None:
    """Verifies original TiRex medians, probabilities and file integrity."""
    network, opts, path, torch = _original(tmp_path)
    history, future = _data()
    targets = torch.tensor(
        history.y.to_numpy().reshape(2, -1), dtype=torch.float32
    )
    expected, _ = network.forecast(
        context=targets, prediction_length=7, output_type="numpy"
    )
    assert np.isfinite(expected).all()
    # An untrained network returns crossing levels, which Falak sorts.
    expected = np.sort(expected, axis=2)
    median = tirex.tirex_model(**opts)
    result = median(history, future, freq="D")
    pd.testing.assert_frame_equal(result.drop(columns="prediction"), future)
    np.testing.assert_allclose(
        result.prediction, expected[:, :, 1].ravel()[::-1]
    )
    predict = tirex.tirex_quantiles(quantiles=(0.9, 0.1), **opts)
    rows = predict(history, future, freq="D")
    np.testing.assert_allclose(
        rows.prediction, expected[:, :, [2, 0]].reshape(-1, 2)[::-1].ravel()
    )
    with pytest.raises(ValueError, match="target-only"):
        median(*_data(True), freq="D")
    with pytest.raises(ValueError, match="grid"):
        tirex.tirex_quantiles(**opts, quantiles=(0.05,))(
            history, future, freq="D"
        )
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        tirex.tirex_model(**opts)(history, future, freq="D")


def second_config() -> dict:
    """Defines a single small TiRex 2 block."""
    return dict(
        num_blocks=1,
        embedding_dim=32,
        input_patch_size=8,
        output_patch_size=8,
        input_ff_dim=64,
        h_expand=4,
        context_len=128,
        future_len=32,
        dropout=0.1,
        quantiles=[0.1, 0.5, 0.9],
        act_func="torch.nn.SiLU",
        use_qk_norm=True,
        tokenizer_cfg=dict(
            input_patch_size=8, output_patch_size=8, input_patch_stride=8
        ),
        scaler_cfg=dict(use_arcsinh=True, binaryaware=True),
        stack_out_norm_config=dict(eps=1e-7),
        tta_diff=False,
        stack_config=dict(
            templates=dict(
                a=dict(
                    time_mixer=dict(
                        model_type="bi-slstm",
                        embedding_dim=32,
                        num_heads=4,
                        rnn_backend="flashrnn-cuda",
                        num_slstm_heads=4,
                    ),
                    variate_mixer=dict(embedding_dim=32, num_heads=4),
                    dropout=0.1,
                    eps=1e-7,
                )
            ),
            recipe=["a"],
        ),
    )


@pytest.mark.parametrize(
    "joint,known", [(False, False), (True, True), (False, True)]
)
def test_second(tmp_path: pathlib.Path, joint: bool, known: bool) -> None:
    """Checks known features and grouped forecasts against TiRex 2."""
    provider = pytest.importorskip("tirex2")
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    config = second_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        network = provider.TiRex2(**config, device="cpu")
        initialize(torch, network)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    tensors.save_file(network.state_dict(), tmp_path / "model.safetensors")
    model = provider.load_model(tmp_path, device="cpu")
    history, future = _data(known)
    groups = [("a", "b")] if joint else [("a",), ("b",)]
    queries = []
    for ids in groups:
        hist = history[history.unique_id.isin(ids)]
        targets = torch.tensor(
            hist.y.to_numpy().reshape(len(ids), -1), dtype=torch.float32
        )
        features = None
        if known:
            frame = pd.concat(
                [hist, future[future.unique_id.isin(ids)]]
            ).sort_values(["unique_id", "ds"])
            features = torch.tensor(
                frame.price.to_numpy().reshape(len(ids), -1),
                dtype=torch.float32,
            )
        queries.append(provider.TimeseriesType(targets, None, features))
    expected = np.concatenate(
        model.forecast(queries, prediction_length=7, output_type="numpy")
    )
    assert np.isfinite(expected).all()
    predict = tirex.tirex2_quantiles(
        tmp_path, quantiles=(0.9, 0.1), joint=joint
    )
    result = predict(history, future, freq="D")
    np.testing.assert_allclose(
        result.prediction,
        expected[:, [2, 0], :].transpose(0, 2, 1).reshape(-1, 2)[::-1].ravel(),
    )
    point = tirex.tirex2_model(tmp_path, joint=joint)(history, future, freq="D")
    np.testing.assert_allclose(
        point.prediction, expected[:, 1, :].ravel()[::-1]
    )
    # The last 26 released days and the next 7 are one step too many.
    late = history.ds >= history.ds.max() - pd.Timedelta(25, "D")
    longer = pd.concat([history[late].drop(columns="y"), future])
    with pytest.raises(ValueError, match="at most 32 steps, but 33"):
        predict(history[~late], longer, freq="D")
    path.write_text(json.dumps({"act_func": "other.module"}), encoding="utf-8")
    with pytest.raises(ValueError, match="SiLU"):
        tirex.tirex2_model(tmp_path)(history, future, freq="D")


@pytest.mark.parametrize("scope", ["head", "full"])
def test_refine_original(tmp_path: pathlib.Path, scope: str) -> None:
    """Verifies which layers changed and native predictions after training."""
    tensors = pytest.importorskip("safetensors.torch")
    network, opts, _, torch = _original(tmp_path)
    history, future = _data()
    fitted = refine.finetune_tirex(
        history,
        tmp_path / "fit",
        horizon=12,
        steps=3,
        batch_size=2,
        scope=scope,
        **opts,
    )
    state = tensors.load_file(fitted / "weights" / "model.safetensors")
    changed = {
        name
        for name, value in network.state_dict().items()
        if not torch.equal(value, state[name])
    }
    layers = {key.startswith("output_patch_embedding.") for key in changed}
    assert layers == ({True, False} if scope == "full" else {True})
    network.load_state_dict(state, strict=True)
    expected, _ = network.forecast(
        context=torch.tensor(
            history.y.to_numpy().reshape(2, -1), dtype=torch.float32
        ),
        prediction_length=7,
        output_type="numpy",
    )
    expected = np.sort(expected, axis=2)
    point = refine.finetuned_model(fitted)
    rows = point(history, future, freq="D")
    np.testing.assert_allclose(rows.prediction, expected[:, :, 1].ravel()[::-1])
    rows = refine.finetuned_quantiles(fitted)(history, future, freq="D")
    np.testing.assert_allclose(
        rows.prediction, expected.reshape(-1, 3)[::-1].ravel()
    )
    resumed = refine.finetune_tirex(
        history,
        tmp_path / "resumed",
        checkpoint=fitted,
        acknowledge_license=True,
        horizon=7,
        steps=1,
    )
    more = refine.finetuned_model(resumed)(history, future, freq="D")
    assert not np.array_equal(more.prediction, expected[:, :, 1].ravel()[::-1])
    with pytest.raises(ValueError, match="cutoff"):
        point(history, future.assign(ds=history.ds.min()), freq="D")


def test_refine_guards(tmp_path: pathlib.Path) -> None:
    """Rejects missing consent, invalid hashes and non-local checkpoints."""
    history, _ = _data()
    train = refine.finetune_tirex
    output = tmp_path / "fit"
    with pytest.raises(ValueError, match="local"):
        train(history, output, horizon=7)
    with pytest.raises(ValueError, match="acknowledge"):
        train(history, output, checkpoint=tmp_path, horizon=7)
    with pytest.raises(ValueError, match="sha256"):
        refine.finetune_tirex2(history, output, horizon=7, sha256="0" * 64)
    pytest.importorskip("safetensors.torch")
    _, opts, _, _ = _original(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        train(history, output, horizon=7, **(opts | {"sha256": "0" * 64}))
    fitted = train(history, output, horizon=7, steps=1, **opts)
    with pytest.raises(ValueError, match="Omit sha256"):
        train(
            history,
            tmp_path / "next",
            horizon=7,
            **(opts | {"checkpoint": fitted}),
        )
    with pytest.raises(ValueError, match="observed context"):
        train(
            history.assign(
                unique_id="a", ds=pd.date_range("2025", periods=len(history))
            ),
            tmp_path / "long",
            horizon=129,
            steps=1,
            **opts,
        )
    assert not (tmp_path / "long").exists()
