# SPDX-License-Identifier: SUL-1.0
"""Checks TimesFM 3 safety, alignment and offline provider equivalence."""

import dataclasses
import json
import math
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _refine_heads
from falak_ml.forecast import refine
from falak_ml.forecast import timesfm3

_LOCAL = {"checkpoint": pathlib.Path("."), "acknowledge_license": True}


def _panel(horizon: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Creates two series on a shared grid with one known feature."""
    days = np.arange(21 + horizon)
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": pd.date_range("2025", periods=len(days)),
                    "y": i + np.sin(days * (i + 1)),
                    "promo": (days % (i + 2)) == 0,
                }
            )
            for i, name in enumerate(("a", "b"))
        ]
    )
    future = frame.index >= 21
    return frame[~future], frame[future].drop(columns="y").iloc[::-1]


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "acknowledge_license"),
        ({"acknowledge_license": 1}, "acknowledge_license"),
        ({"checkpoint": pathlib.Path(".")}, "acknowledge_license"),
        ({"checkpoint": "other/repo"}, "pathlib.Path"),
        ({"revision": "main"}, "commit"),
        ({"checkpoint": pathlib.Path("."), "revision": "a" * 40}, "local"),
        ({**_LOCAL, "quantiles": None}, "required"),
        ({**_LOCAL, "joint": 1}, "boolean"),
        ({**_LOCAL, "device": "gpu"}, "device"),
        ({**_LOCAL, "batch_size": 0}, "positive"),
    ],
)
def test_settings(options: dict, message: str) -> None:
    """Validates license acknowledgment and settings without a download."""
    with pytest.raises(ValueError, match=message):
        timesfm3.timesfm3_quantiles(**options)


def test_dependency_and_release_safety() -> None:
    """Rejects leaking input and gives an install hint for missing extras."""
    history, future = _panel()
    point = timesfm3.timesfm3_model(acknowledge_license=True)
    with pytest.raises(ValueError, match="Only history"):
        point(history, future.assign(y=42), freq="D")
    with pytest.raises(ValueError, match="regular"):
        point(history, future.iloc[1:], freq="D")
    with mock.patch("importlib.import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match=r"falak-ml\[timesfm3\]"):
            point(history, future, freq="D")
    module = mock.Mock()
    module.cuda.is_available.return_value = False
    with mock.patch("importlib.import_module", return_value=module):
        with pytest.raises(ValueError, match="CUDA is unavailable"):
            timesfm3.timesfm3_model(acknowledge_license=True, device="cuda")(
                history, future, freq="D"
            )


def test_metadata(tmp_path: pathlib.Path) -> None:
    """Requires pinned safetensors and refuses pickle fallback."""
    history, future = _panel()
    point = timesfm3.timesfm3_model(acknowledge_license=True)
    module = mock.Mock()
    module.snapshot_download.return_value = str(tmp_path)
    with mock.patch("importlib.import_module", return_value=module):
        with pytest.raises(ValueError, match="model.safetensors"):
            point(history, future, freq="D")
        module.snapshot_download.assert_called_once_with(
            repo_id="google/timesfm-3.0-pytorch",
            revision="297aa8f81ab7e152fa70c00de64e2da596d50572",
            allow_patterns=["config.json", "model.safetensors"],
            token=False,
        )
        (tmp_path / "model.safetensors").touch()
        metadata = tmp_path / "config.json"
        metadata.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="plain"):
            point(history, future, freq="D")
        config = {"transformer_config": {}, "residual_block_config": {}}
        metadata.write_text(
            json.dumps(dict(config, quantiles=[0.1, 0.7])), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="including 0.5"):
            point(history, future, freq="D")


def offline_model(tmp_path: pathlib.Path) -> None:
    """Saves random local parameters using the provider's own architecture."""
    provider = pytest.importorskip("timesfm3")
    torch = pytest.importorskip("torch")
    layer = provider.TransformerConfig(
        model_dims=16,
        hidden_dims=32,
        num_heads=2,
        attention_norm="rms",
        feedforward_norm="rms",
        qk_norm="none",
        use_bias=True,
        use_rope_seq=True,
        use_rope_var=True,
        ff_activation="relu",
        deterministic=True,
        training=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22)
        model = provider.TimesFM3Torch(
            input_patch_len=8,
            output_patch_len=16,
            quantiles=list(np.arange(1, 10) / 10),
            transformer_config=dataclasses.asdict(
                provider.StackedTransformersConfig(2, layer)
            ),
            residual_block_config=dataclasses.asdict(
                provider.ResidualBlockConfig(32, 16, True, "relu")
            ),
        )
        model.save_pretrained(tmp_path)


@pytest.fixture(name="checkpoint")
def _checkpoint(tmp_path: pathlib.Path) -> pathlib.Path:
    offline_model(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "joint, horizon, known",
    [(False, 3, True), (True, 17, True), (False, 1, False)],
)
def test_native_reference(
    checkpoint: pathlib.Path, joint: bool, horizon: int, known: bool
) -> None:
    """Matches provider outputs for independent, joint and long forecasts."""
    provider = pytest.importorskip("timesfm3")
    history, future = _panel(horizon)
    reference = provider.TimesFM3Forecaster.from_pretrained(
        str(checkpoint), device="cpu", local_files_only=True
    )
    contexts = history.y.to_numpy().reshape(2, -1)
    features = None
    if known:
        features = np.concatenate(
            [
                history.promo.to_numpy().reshape(2, -1),
                future.iloc[::-1].promo.to_numpy().reshape(2, -1),
            ],
            axis=1,
        )
    else:
        history, future = history.drop(columns="promo"), future.drop(
            columns="promo"
        )
    if joint:
        expected = reference.predict(
            contexts,
            horizon,
            past_future_covariates=features,
            return_quantiles=True,
        ).quantiles
    else:
        expected = np.array(
            [
                reference.predict(
                    context,
                    horizon,
                    past_future_covariates=features[i] if known else None,
                    return_quantiles=True,
                ).quantiles
                for i, context in enumerate(contexts)
            ]
        )
    levels = (0.9, 0.1, 0.5)
    predict = timesfm3.timesfm3_quantiles(
        checkpoint,
        quantiles=levels,
        acknowledge_license=True,
        joint=joint,
        batch_size=1,
    )
    actual = predict(history.iloc[::-1], future, freq="D")
    assert actual["quantile"].tolist() == list(levels) * len(future)
    np.testing.assert_allclose(
        actual.prediction,
        expected[:, :, [8, 0, 4]].reshape(-1, 3)[::-1].ravel(),
    )
    point = timesfm3.timesfm3_model(
        checkpoint, acknowledge_license=True, joint=joint, batch_size=1
    )
    result = point(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"), future[["unique_id", "ds"]]
    )
    np.testing.assert_allclose(
        result.prediction, expected[:, :, 4].ravel()[::-1]
    )


def test_limit_and_shape(checkpoint: pathlib.Path) -> None:
    """Checks trained levels, model width, output shape and finiteness."""
    history, future = _panel()
    with pytest.raises(ValueError, match="checkpoint grid"):
        timesfm3.timesfm3_quantiles(
            checkpoint, quantiles=(0.51,), acknowledge_license=True
        )(history, future, freq="D")
    features = {f"x{i}": i for i in range(15)}
    with pytest.raises(ValueError, match="variates"):
        timesfm3.timesfm3_model(
            checkpoint, acknowledge_license=True, joint=True
        )(history.assign(**features), future.assign(**features), freq="D")
    provider = pytest.importorskip("timesfm3")
    point = timesfm3.timesfm3_model(checkpoint, acknowledge_license=True)
    with mock.patch.object(
        provider.TimesFM3Forecaster, "predict_batch"
    ) as call:
        call.return_value = []
        with pytest.raises(ValueError, match="shape"):
            point(history, future, freq="D")
        call.return_value = [mock.Mock(quantiles=np.full((3, 9), np.nan))] * 2
        with pytest.raises(ValueError, match="non-finite"):
            point(history, future, freq="D")


def test_mismatched_weights(checkpoint: pathlib.Path) -> None:
    """Rejects unused parameters before returning any forecasts."""
    tensors = pytest.importorskip("safetensors.torch")
    weights = checkpoint / "model.safetensors"
    state = tensors.load_file(weights)
    state["extra"] = next(iter(state.values())).clone()
    tensors.save_file(state, weights)
    with pytest.raises(ValueError, match="Weights do not match"):
        timesfm3.timesfm3_model(checkpoint, acknowledge_license=True)(
            *_panel(), freq="D"
        )


def test_refine_local_only(tmp_path: pathlib.Path) -> None:
    """Requires explicit research terms and a local copy before loading."""
    history, _ = _panel()
    fit = refine.finetune_timesfm3
    for source in (None, "google/timesfm-3.0-pytorch"):
        with pytest.raises(ValueError, match="local checkpoint"):
            fit(history, tmp_path / "fit", horizon=3, checkpoint=source)
    with pytest.raises(ValueError, match="acknowledge_license"):
        fit(history, tmp_path / "fit", horizon=3, checkpoint=tmp_path)


@pytest.mark.parametrize("scope", ["head", "full"])
def test_refine_head(checkpoint: pathlib.Path, scope: str) -> None:
    """Updates the selected layers and restores point and quantile paths."""
    archive = pytest.importorskip("safetensors.torch")
    history, future = _panel()
    history, future = history.drop(columns="promo"), future.drop(
        columns="promo"
    )
    with mock.patch(
        "huggingface_hub.snapshot_download", side_effect=AssertionError
    ):
        fit = refine.finetune_timesfm3(
            history,
            checkpoint / "fit",
            checkpoint=checkpoint,
            horizon=3,
            acknowledge_license=True,
            steps=2,
            batch_size=2,
            context_length=13,
            learning_rate=0.001,
            scope=scope,
        )
        point = refine.finetuned_model(fit)
        predicted = point(history, future, freq="D")
        original = timesfm3.timesfm3_model(
            checkpoint, acknowledge_license=True
        )(history, future, freq="D")
        quantiles = refine.finetuned_quantiles(fit)(history, future, freq="D")
    before = archive.load_file(checkpoint / "model.safetensors")
    after = archive.load_file(fit / "weights" / "model.safetensors")
    assert before.keys() == after.keys()
    changed = {name for name in before if not before[name].equal(after[name])}
    layers = {key.startswith("output_head.") for key in changed}
    assert layers == ({True, False} if scope == "full" else {True})
    assert np.isfinite(predicted.prediction).all()
    assert not np.allclose(original.prediction, predicted.prediction)
    median = quantiles.loc[quantiles["quantile"] == 0.5, "prediction"]
    np.testing.assert_allclose(predicted.prediction, median)
    with pytest.raises(ValueError, match="cutoff"):
        point(history[history.ds < history.ds.max()], future, freq="D")


def test_refine_loss(checkpoint: pathlib.Path) -> None:
    """Matches native raw deciles in units of the spread of each context."""
    provider = pytest.importorskip("timesfm3")
    head = _refine_heads.load("timesfm3", checkpoint, "cpu")
    reference = provider.TimesFM3Forecaster.from_pretrained(
        str(checkpoint), device="cpu", local_files_only=True
    )
    x = _panel()[0].y.to_numpy(dtype=np.float32).reshape(2, -1)
    y = x[:, :17]
    raw = reference.predict_batch(
        list(x), 17, return_quantiles=True, sort_quantiles=False
    )
    error = y[:, :, None] - np.stack([row.quantiles for row in raw])
    error /= x.std(axis=1)[:, None, None]
    levels = np.arange(1, 10) / 10
    expected = np.maximum(levels * error, (levels - 1) * error).mean()
    batch = head.torch.tensor(x), head.torch.tensor(y)
    assert head.loss(*batch).item() == pytest.approx(expected)
    with head.torch.no_grad():
        assert head.loss(*batch).item() == pytest.approx(expected)
    for parameter in head.parameters:
        parameter.requires_grad_(False)
    with pytest.raises(ValueError, match="gradients"):
        head.loss(*batch)


@pytest.mark.parametrize("first", [[], [5.0] * 8, [5.0] * 16])
def test_gradient_without_spread(checkpoint: pathlib.Path, first) -> None:
    """Follows the loss when the first patch has one step or equal values."""
    torch = pytest.importorskip("torch")
    head = _refine_heads.load("timesfm3", checkpoint, "cpu")
    rng = np.random.default_rng(3)
    # Quarters have no rounding errors that would pass for a spread.
    values = np.concatenate((first, rng.integers(8, 32, size=12) / 4))
    x, y = torch.tensor(values, dtype=torch.float32)[None].split(
        [len(values) - 3, 3], 1
    )
    head.loss(x, y).backward()
    slopes = [p.grad.clone() for p in head.parameters]
    size = math.sqrt(sum(slope.square().sum().item() for slope in slopes))
    assert size > 0

    def loss(step: float) -> float:
        with torch.no_grad():
            for weight, slope in zip(head.parameters, slopes):
                weight += step * slope / size
            return head.loss(x, y).item()

    change = loss(0.01) - loss(-0.02)
    np.testing.assert_allclose(change / 0.02, size, rtol=0.02)
