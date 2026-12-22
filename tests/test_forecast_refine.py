# SPDX-License-Identifier: SUL-1.0
"""Fits and reloads tiny, local models with the real provider architectures."""

import dataclasses
import hashlib
import importlib
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _refine_heads
from falak_ml.forecast import baselines
from falak_ml.forecast import panel
from falak_ml.forecast import patchtstfm
from falak_ml.forecast import refine
from falak_ml.forecast import runner


def _source(family: str, tmp_path: pathlib.Path) -> pathlib.Path:
    """Uses the initialized network from each provider's reference tests."""
    folder = tmp_path / family
    folder.mkdir()
    if family == "tirex2":
        helper = importlib.import_module("tests.test_forecast_tirex")
        provider = pytest.importorskip("tirex2")
        torch = pytest.importorskip("torch")
        tensors = pytest.importorskip("safetensors.torch")
        config = helper.second_config()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(45)
            network = provider.TiRex2(**config, device="cpu")
            helper.initialize(torch, network)
        path = folder / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        tensors.save_file(network.state_dict(), folder / "model.safetensors")
        return folder
    if family == "timesfm":
        pytest.importorskip("torch")
        pytest.importorskip("transformers", minversion="5.27.1")
    suffix = "timesfm_network" if family == "timesfm" else family
    module = importlib.import_module(f"tests.test_forecast_{suffix}")
    name = "_network" if family == "timesfm" else "_checkpoint"
    getattr(module, name).__wrapped__(folder)
    return folder


def _module(family: str):
    """Finds the module with the forecasters of one family."""
    name = "tirex" if family == "tirex2" else family
    return importlib.import_module(f"falak_ml.forecast.{name}")


def _data() -> pd.DataFrame:
    """Delays each observation by one day."""
    dates = pd.date_range("2025-01-01", periods=35).repeat(2)
    return pd.DataFrame(
        dict(
            unique_id=["a", "b"] * 35,
            ds=dates,
            available_at=dates + pd.Timedelta(1, "D"),
            y=np.sin(np.arange(70) / 10),
        )
    )


@pytest.mark.parametrize(
    "family, prefix",
    [
        ("patchtstfm", "backbone.out_layer."),
        ("toto1", "model.output_distribution."),
        ("timesfm", "output_projection_"),
        ("t0", "decoder."),
        ("tirex2", "output_patch_embedding."),
    ],
)
@pytest.mark.parametrize("scope", ["head", "full"])
@pytest.mark.parametrize("rank", [None, 1])
def test_real_fit(
    tmp_path: pathlib.Path,
    family: str,
    prefix: str,
    scope: str,
    rank: int | None,
) -> None:
    """Updates the selected layers using only released labels."""
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    data = _data()
    source = _source(family, tmp_path)
    original = source / "model.safetensors"
    digest = hashlib.sha256(original.read_bytes()).digest()
    train = getattr(refine, f"finetune_{family}")
    origin = pd.Timestamp("2025-01-25")
    options = dict(
        checkpoint=source,
        origin=origin,
        horizon=4,
        steps=3,
        batch_size=3,
        context_length=12,
        scope=scope,
        lora_rank=rank,
    )
    fit = train(data, tmp_path / "fit", **options)
    record = json.loads((fit / "falak_fit.json").read_text(encoding="utf-8"))
    assert record["scope"] == scope
    assert record["lora_rank"] == rank
    assert len(record["losses"]) == 3
    assert np.isfinite(record["losses"]).all()
    assert record["history_end"] == "2025-01-23T00:00:00"
    assert record["prediction_length"] == 5
    assert hashlib.sha256(original.read_bytes()).digest() == digest
    before = tensors.load_file(original)
    after = tensors.load_file(fit / "weights/model.safetensors")
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert any(k.startswith(prefix) for k in changed)
    assert any(not k.startswith(prefix) for k in changed) == (scope == "full")
    if rank is not None:
        assert all(before[k].ndim == 2 for k in changed)
        eligible = {
            k
            for k, weight in before.items()
            if (scope == "full" or k.startswith(prefix))
            and k.endswith(".weight")
            and weight.ndim == 2
            and rank * sum(weight.shape) < weight.numel()
        }
        assert record["trainable_parameters"] == sum(
            rank * sum(before[k].shape) for k in eligible
        )
    data.loc[data.available_at >= origin, "y"] = 1e6
    other = train(data, tmp_path / "poisoned", **options)
    repeated = tensors.load_file(other / "weights/model.safetensors")
    assert all(torch.equal(after[k], repeated[k]) for k in after)

    plan = panel.prepare(data)
    window = plan.window(origin, 4)
    model = refine.finetuned_model(fit)
    results = model(*window, freq="D")
    assert len(results) == 10
    assert np.isfinite(results.prediction).all()
    module = _module(family)
    base = getattr(module, f"{family}_model")(source)
    baseline = base(*window, freq="D")
    assert not results.prediction.equals(baseline.prediction)
    quantiles = refine.finetuned_quantiles(fit, num_samples=20)
    distribution = quantiles(*window, freq="D")
    assert len(distribution) == 30
    pd.testing.assert_frame_equal(distribution, quantiles(*window, freq="D"))
    with pytest.raises(ValueError, match="cutoff"):
        model(*plan.window(pd.Timestamp("2025-01-24"), 4), freq="D")
    with pytest.raises(ValueError, match="frequency"):
        model(*window, freq="h")


def test_saved_fit(tmp_path: pathlib.Path) -> None:
    """Accepts a later continuation and defends the fit date on both paths."""
    source = _source("patchtstfm", tmp_path)
    train = refine.finetune_patchtstfm
    data = _data()
    origin = pd.Timestamp("2025-01-25")
    path = train(
        data,
        tmp_path / "first",
        horizon=4,
        checkpoint=source,
        steps=2,
        origin=origin,
    )
    new = tmp_path / "new"
    with pytest.raises(FileExistsError):
        train(data, path, horizon=1)
    with pytest.raises(ValueError, match="family"):
        refine.finetune_t0(data, new, horizon=2, checkpoint=path)
    for previous in (path, path / "weights"):
        with pytest.raises(ValueError, match="cutoff"):
            train(
                data,
                new,
                horizon=2,
                origin=pd.Timestamp("2025-01-24"),
                checkpoint=previous,
            )
        assert not new.exists()
    train(data, new, horizon=2, checkpoint=path / "weights", steps=1)
    plan = panel.prepare(data)
    predict = refine.finetuned_model(new)
    with pytest.raises(ValueError, match="cutoff"):
        predict(*plan.window(origin, 4), freq="D")
    with pytest.raises(ValueError, match="quantile"):
        refine.finetuned_quantiles(new, quantiles=None)
    record = new / "falak_fit.json"
    content = json.loads(record.read_text(encoding="utf-8"))
    assert content["origin"] == plan.next_date.isoformat()
    for invalid in ({}, content | {"history_end": content["origin"]}):
        record.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="metadata"):
            refine.finetuned_model(new)


@pytest.mark.parametrize(
    "option,value",
    [
        ("batch_size", -1),
        ("steps", False),
        ("context_length", 0),
        ("learning_rate", np.inf),
        ("learning_rate", True),
        ("seed", -1),
        ("device", "invalid"),
        ("scope", "invalid"),
    ],
)
def test_invalid_options(tmp_path: pathlib.Path, option: str, value) -> None:
    """Rejects invalid settings before contacting the repository."""
    with pytest.raises(ValueError, match=option):
        refine.finetune_t0(
            _data(), tmp_path / "fit", horizon=1, **{option: value}
        )


def test_missing_extras(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Reports missing extras before attempting to download weights."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    with pytest.raises(ImportError, match="t0"):
        refine.finetune_t0(_data(), tmp_path / "fit", horizon=1)


def test_small_history(tmp_path: pathlib.Path) -> None:
    """Fails without writing weights when targets cannot be used."""
    source = _source("patchtstfm", tmp_path)
    train = refine.finetune_patchtstfm
    data = _data()
    destination = tmp_path / "adjusted"
    with pytest.raises(ValueError, match="float32"):
        train(data.assign(y=1e45), destination, horizon=1, checkpoint=source)
    with pytest.raises(ValueError, match="context steps"):
        train(data, destination, horizon=2, max_history=4, checkpoint=source)
    with pytest.raises(ValueError, match="leaves no context"):
        train(
            pd.concat(
                [
                    data,
                    data.assign(
                        ds=data.ds + pd.Timedelta(35, "D"),
                        available_at=data.available_at + pd.Timedelta(35, "D"),
                    ),
                ]
            ),
            destination,
            horizon=32,
            checkpoint=source,
        )
    assert not destination.exists()


@pytest.mark.parametrize("family,horizon", [("timesfm", 8), ("tirex2", 32)])
def test_release_gap(tmp_path: pathlib.Path, family: str, horizon: int) -> None:
    """Counts the unreleased day against the trained provider horizon."""
    source = _source(family, tmp_path)
    train = getattr(refine, f"finetune_{family}")
    data = _data()
    extra = data.assign(
        ds=data.ds + pd.Timedelta(35, "D"),
        available_at=data.available_at + pd.Timedelta(35, "D"),
    )
    with pytest.raises(ValueError, match="prediction length"):
        train(
            pd.concat([data, extra]),
            tmp_path / "adjusted",
            horizon=horizon,
            checkpoint=source,
        )


def test_held_out_weeks(tmp_path: pathlib.Path) -> None:
    """Uses one fitted head across four held-out weeks and the next forecast."""
    source = _source("patchtstfm", tmp_path)
    path = tmp_path / "daily.csv"
    data = _data()
    second = data.assign(
        ds=data.ds + pd.Timedelta(35, "D"),
        available_at=data.available_at + pd.Timedelta(35, "D"),
    )
    pd.concat([data, second]).to_csv(path, index=False)
    plan = panel.prepare(path)
    fit = refine.finetune_patchtstfm(
        path,
        tmp_path / "fits" / "first",
        horizon=7,
        origin=plan.dates[-28],
        steps=20,
        batch_size=4,
        seed=17,
        checkpoint=source,
    )
    result = runner.run(
        path,
        {
            "weekly": baselines.seasonal(7),
            "original": patchtstfm.patchtstfm_model(source),
            "fitted": refine.finetuned_model(fit),
        },
        horizon=7,
        step=7,
        windows=4,
    )
    fitted = result.backtest[result.backtest.model == "fitted"]
    assert len(fitted) == 56
    assert fitted.ds.min() == plan.dates[-28]
    history, future = plan.window(plan.next_date, 7)
    predict = refine.finetuned_quantiles(fit)
    bands = predict(history, future, freq=plan.freq)
    assert len(bands[bands.ds >= plan.next_date]) == 42
    assert len(result.future[result.future.model == "fitted"]) == 14


@pytest.mark.parametrize("family", ["toto1", "tirex2"])
def test_joint_fit(tmp_path: pathlib.Path, family: str, monkeypatch) -> None:
    """Keeps related targets aligned during training, loading and updates."""
    source = _source(family, tmp_path)
    data = _data()
    origin = pd.Timestamp("2025-01-25")
    options = dict(
        origin=origin,
        horizon=4,
        steps=2,
        batch_size=3,
        context_length=12,
        scope="full",
        joint=True,
    )
    train = getattr(refine, f"finetune_{family}")
    load = _refine_heads.load
    history = data[data.available_at < origin].y.to_numpy().reshape(-1, 2)
    windows = np.lib.stride_tricks.sliding_window_view(history, 17, axis=0)
    sampled = []

    def checked_load(*args, **kwargs):
        head = load(*args, **kwargs)

        def loss(x, y):
            batch = np.concatenate((x.numpy(), y.numpy()), axis=-1)
            assert batch.shape == (3, 2, 17)
            for pair in batch:
                assert any(np.allclose(pair, target) for target in windows)
            sampled.append(batch)
            return head.loss(x, y)

        return dataclasses.replace(head, loss=loss)

    with monkeypatch.context() as patch:
        patch.setattr(_refine_heads, "load", checked_load)
        fit = train(data, tmp_path / "joint", checkpoint=source, **options)
    assert len(sampled) == 2
    record = json.loads((fit / "falak_fit.json").read_text(encoding="utf-8"))
    assert record["joint_series"] == ["a", "b"]
    assert np.isfinite(record["losses"]).all()
    window = panel.prepare(data).window(origin, 4)
    module = _module(family)
    factory = getattr(module, f"{family}_model")
    model = refine.finetuned_model(fit)
    result = model(*window, freq="D")
    same = factory(fit / "weights", joint=True)(*window, freq="D")
    separate = factory(fit / "weights")(*window, freq="D")
    pd.testing.assert_frame_equal(result, same)
    assert not result.prediction.equals(separate.prediction)
    factory = getattr(module, f"{family}_quantiles")
    samples = {"num_samples": 12} if family == "toto1" else {}
    expected = factory(fit / "weights", joint=True, **samples)
    quantiles = refine.finetuned_quantiles(fit, **samples)
    pd.testing.assert_frame_equal(
        quantiles(*window, freq="D"), expected(*window, freq="D")
    )
    other = data.replace({"unique_id": {"b": "c"}})
    with pytest.raises(ValueError, match="same series"):
        model(*panel.prepare(other).window(origin, 4), freq="D")
    with pytest.raises(ValueError, match="same series"):
        train(other, tmp_path / "wrong", checkpoint=fit, **options)
    with pytest.raises(ValueError, match="joint"):
        train(data, tmp_path / "wrong", horizon=4, checkpoint=fit)
    train(data, tmp_path / "continued", checkpoint=fit, **options)
    del record["joint_series"]
    (fit / "falak_fit.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="joint"):
        refine.finetuned_model(fit)


@pytest.mark.parametrize("value", [True, 1, "false"])
def test_unsupported_joint(tmp_path: pathlib.Path, value) -> None:
    """A single-channel checkpoint cannot silently drop related series."""
    with pytest.raises(ValueError, match="joint"):
        refine.finetune_patchtstfm(
            _data(), tmp_path / "fit", horizon=4, joint=value
        )
