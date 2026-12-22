# SPDX-License-Identifier: SUL-1.0
"""Pretrained models on several devices repeat the forecasts of one."""

import gc
import json
import shutil
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _hub_devices
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _observed
from falak_ml.forecast import _shared
from falak_ml.forecast import hub
from falak_ml.forecast import patchtstfm

_ID, _COMMIT = next(iter(patchtstfm.REVISIONS.items()))


def _state(torch):
    """Draws reproducible weights for a network with one small block."""
    shapes = {}
    for part, width in (("in_layer", 8), ("out_layer", 40)):
        shapes[part + ".layer1"] = (8, 8)
        shapes[part + ".layer2"] = shapes[part + ".residual"] = (width, 8)
    shapes |= {
        "blocks.0.norm1": (8,),
        "blocks.0.norm2": (8,),
        "blocks.0.attn.qkv": (24, 8),
        "blocks.0.attn.proj": (8, 8),
        "blocks.0.mlp.layers.0": (32, 8),
        "blocks.0.mlp.layers.4": (8, 32),
    }
    draw = torch.Generator().manual_seed(5)
    state = {"backbone.pos_embed.embedding.weight": (8, 8)}
    for name, size in shapes.items():
        state[f"backbone.{name}.weight"] = size
        state[f"backbone.{name}.bias"] = size[:1]
    return {
        name: torch.randn(size, generator=draw) * 0.2
        for name, size in state.items()
    }


@pytest.fixture(name="cache")
def fixture_cache(tmp_path, monkeypatch):
    """Stores a tiny checkpoint where downloads of the official one go."""
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    constants = pytest.importorskip("huggingface_hub.constants")
    repository = tmp_path / ("models--" + _ID.replace("/", "--"))
    folder = repository / "snapshots" / _COMMIT
    folder.mkdir(parents=True)
    config = dict(
        model_type="patchtst_fm",
        context_length=32,
        n_patch=8,
        n_layer=1,
        n_head=2,
        d_patch=4,
        d_model=8,
        num_quantile=9,
        pretrain_mask_cont=2,
        quantile_levels=[i / 10 for i in range(1, 10)],
    )
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors.save_file(_state(torch), folder / "model.safetensors")
    # The other processes read the variables, this one read them already.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    return repository


def _panel(horizon=3):
    """Mixes series of two lengths and requests them out of order."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-01-01", periods=30 + horizon)
    frames = [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": dates[start:],
                "y": rng.normal(size=len(dates) - start) + level,
            }
        )
        for name, start, level in (
            ("d", 0, 1),
            ("a", 9, 20),
            ("c", 0, 300),
            ("b", 9, 4),
            ("e", 0, 50),
        )
    ]
    rows = pd.concat(frames, ignore_index=True)
    known = rows["ds"] < dates[30]
    future = rows.loc[~known, ["unique_id", "ds"]]
    return rows[known].reset_index(drop=True), future.iloc[::-1]


@pytest.mark.parametrize("quantiles", [None, (0.1, 0.5)])
def test_two_processes_repeat_one(cache, quantiles):
    del cache
    history, future = _panel()
    options = dict(quantiles=quantiles, batch_size=2, device="cpu")
    one = forecast.hub_model("patchtstfm", _ID, **options)
    two = forecast.hub_model("patchtstfm", _ID, devices=2, **options)
    expected = one(history, future, freq="D")
    actual = two(history, future, freq="D")
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-5)
    # The processes keep the weights and answer the next request.
    # pylint: disable=protected-access
    workers = two._pool._group.workers
    pd.testing.assert_frame_equal(
        two(history, future.iloc[::-1], freq="D"),
        one(history, future.iloc[::-1], freq="D"),
        rtol=1e-5,
    )
    assert workers is two._pool._group.workers and len(workers) == 2
    del two
    gc.collect()
    assert all(worker.process.returncode is not None for worker in workers)


def test_a_failure_names_its_device_and_the_next_call_starts_again(cache):
    """Missing weights fail in the other process. Restored ones work."""
    history, future = _panel()
    model = forecast.hub_model("patchtstfm", _ID, devices=2, device="cpu")
    folder = cache / "snapshots" / _COMMIT
    shutil.move(folder / "config.json", cache / "config.json")
    with pytest.raises(ValueError, match="requires config.json") as caught:
        model(history, future, freq="D")
    assert "process for cpu" in caught.value.__notes__[0]
    shutil.move(cache / "config.json", folder / "config.json")
    assert model(history, future, freq="D")["prediction"].notna().all()


def test_one_series_needs_no_processes(cache):
    del cache
    history, future = _panel()
    model = forecast.hub_model("patchtstfm", _ID, devices=2, device="cpu")
    result = model(
        history[history["unique_id"] == "a"],
        future[future["unique_id"] == "a"],
        freq="D",
    )
    assert len(result) == 3 and "_pool" not in vars(model)


def test_shared_batches_count_past_and_known_inputs():
    """A batch of six rows holds two series with a known and a past input."""
    pool = mock.Mock()
    options = dict(covariates=True, cross_learning=True, batch_size=6)
    model = forecast.hub_model("chronos", "amazon/chronos-3-tiny", **options)
    model.__dict__["_pool"] = pool
    rows = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 12),
            "ds": np.tile(pd.date_range("2025", periods=12), 2),
            "y": 1.0,
            "price": 2.0,
            "visits": 3.0,
            "known_at": pd.Timestamp("2024"),
        }
    )
    for past, block in (((), 3), (("visits",), 2)):
        plan = _observed.prepare(rows, "D", ("price",), past, (), ())
        history, future = plan.window(rows["ds"].iloc[10], 2)
        # pylint: disable=protected-access
        model._spread(history, future, "D")
        assert pool.forecast.call_args.args[-1] == block


def test_blocks_stay_whole():
    """Series in one batch can influence each other and stay together."""
    names = [f"s{index}" for index in range(10)]
    labels = _hub_devices.shares(names[::-1], 2, 3)
    assert labels.index.tolist() == names
    assert labels.tolist() == [0] * 6 + [1] * 4
    assert set(_hub_devices.shares(names[:3], 4, 4)) == {0}
    assert _hub_devices.shares(names, 5, 1).tolist() == sorted([*range(5)] * 2)


def test_rows_keep_their_release_times():
    history, future = _panel()
    marks = np.arange(len(history)) % 2 == 0
    history.attrs = {
        "forecast_releases": _shared.times(history["ds"]),
        "forecast_filled": _shared.Shared(marks),
    }
    labels = pd.Series({"a": 1, "b": 0, "c": 1, "d": 0, "e": 0})
    parts = _checkpoint_forecast.split(history, future, labels)
    assert [set(past["unique_id"]) for past, *_ in parts] == [
        {"b", "d", "e"},
        {"a", "c"},
    ]
    for past, grid, rows in parts:
        assert past.attrs["forecast_releases"] == tuple(past["ds"])
        pd.testing.assert_frame_equal(grid, future.iloc[rows])
    assert (
        sum(sum(p.attrs["forecast_filled"]) for p, *_ in parts) == marks.sum()
    )


def test_a_saved_choice_opens_with_other_gpus(monkeypatch):
    """A single device leaves the description of older releases unchanged."""
    # pylint: disable=protected-access
    single = forecast.hub_model("patchtstfm", _ID)
    assert "devices" not in single.arguments()
    monkeypatch.setattr(hub, "_gpus", lambda: 3)
    two = forecast.hub_model("patchtstfm", _ID, devices=2)
    assert two._names == ["cuda:0", "cuda:1"]
    saved = _local_recipes.encode(two)
    monkeypatch.setattr(hub, "_gpus", lambda: 0)
    with pytest.warns(UserWarning, match="no NVIDIA GPU"):
        restored = _local_recipes.decode(saved)
    assert restored._names == ["cpu"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"devices": 0}, "'all' or a positive number"),
        ({"devices": 2}, "needs 2 NVIDIA GPUs"),
        ({"devices": 2, "device": "cpu", "joint": True}, "one device"),
    ],
)
def test_impossible_devices(monkeypatch, options, message):
    monkeypatch.setattr(hub, "_gpus", lambda: 1)
    with pytest.raises(ValueError, match=message):
        forecast.hub_model("patchtstfm", _ID, **options)
