# SPDX-License-Identifier: SUL-1.0
"""Checks original Toto deployment against offline provider forecasts."""

import json
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _toto1_network
from falak_ml.forecast import hub_model
from falak_ml.forecast import Predictor
from falak_ml.forecast import toto1


def _panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2025", periods=19)
    history = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 13),
            "ds": np.tile(dates[:13], 2),
            "y": np.random.default_rng(17).normal(4.0, 1.0, 26),
        }
    )
    future = pd.DataFrame(
        {"unique_id": np.repeat(["a", "b"], 6), "ds": np.tile(dates[13:], 2)}
    )
    return history, future


@pytest.fixture(name="checkpoint")
def _checkpoint(tmp_path: pathlib.Path) -> pathlib.Path:
    """Builds a tiny network matching the reference model's tensor schema."""
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    config = dict(
        patch_size=4,
        stride=4,
        embed_dim=16,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=32,
        spacewise_every_n_layers=2,
        scaler_cls="<class 'model.scaler.CausalPatchStdMeanScaler'>",
        output_distribution_classes=[
            "<class 'model.distribution.MixtureOfStudentTsOutput'>"
        ],
        output_distribution_kwargs={"k_components": 3},
        spacewise_first=False,
        stabilize_with_global=True,
        scale_factor_exponent=10.0,
    )
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shapes = {}

    def linear(name: str, width: int, output: int) -> None:
        shapes[f"model.{name}.weight"] = (output, width)
        shapes[f"model.{name}.bias"] = (output,)

    linear("patch_embed.projection", 4, 16)
    linear("unembed", 16, 64)
    for name in ("loc_proj", "scale_proj", "df", "mixture_weights"):
        linear("output_distribution." + name, 16, 3)
    for index in range(2):
        layer = f"transformer.layers.{index}."
        for norm in ("norm1", "norm2"):
            shapes[f"model.{layer}{norm}.scale"] = (16,)
        linear(layer + "attention.wQKV", 16, 48)
        linear(layer + "attention.wO", 16, 16)
        linear(layer + "mlp.0.w12", 16, 64)
        linear(layer + "mlp.0.w3", 32, 16)
    rng = np.random.default_rng(67)
    params = {
        key: (
            torch.ones(shape)
            if key.endswith(".scale")
            else torch.tensor(rng.normal(0, 0.15, shape), dtype=torch.float32)
        )
        for key, shape in sorted(shapes.items())
    }
    tensors.save_file(params, tmp_path / "model.safetensors")
    return tmp_path


@pytest.mark.parametrize("joint", [False, True])
def test_provider_mean(checkpoint: pathlib.Path, joint: bool) -> None:
    """Checks partial patches and recursion against toto-ts 0.2.0 on CPU."""
    history, future = _panel()
    expected = (
        [
            [3.3341281, 3.241225, 3.3475885, 3.4087238, 3.342879, 3.2196558],
            [4.262522, 4.253394, 4.1942854, 4.2645087, 4.3097734, 4.148215],
        ]
        if joint
        else [
            [3.2976365, 3.2238574, 3.2775576, 3.279176, 3.318843, 3.1675336],
            [4.3011446, 4.2204113, 4.2611175, 4.33094, 4.3238797, 4.1799335],
        ]
    )
    model = toto1.toto1_model(checkpoint, joint=joint)
    keys = future.sample(frac=1, random_state=12)
    output = model(history, keys, freq="D")
    pd.testing.assert_frame_equal(output.drop(columns="prediction"), keys)
    np.testing.assert_allclose(
        output.sort_index().prediction.to_numpy().reshape(2, 6),
        expected,
        rtol=0,
        atol=2e-6,
    )


@pytest.mark.parametrize("joint", [False, True])
def test_sampled_quantiles(checkpoint: pathlib.Path, joint: bool) -> None:
    """Checks repeatability when the last path batch is shorter."""
    history, future = _panel()
    model = toto1.toto1_quantiles(checkpoint, joint=joint, num_samples=19)
    output = model(history, future, freq="D")
    pd.testing.assert_frame_equal(output, model(history, future, freq="D"))
    values = output.prediction.to_numpy().reshape(len(future), 3)
    assert np.all(np.diff(values, axis=1) > 0)
    assert np.array_equal(output["quantile"], np.tile([0.1, 0.5, 0.9], 12))
    if not joint:
        separate = model(history.iloc[:13], future.iloc[:6], freq="D")
        pd.testing.assert_frame_equal(output.iloc[:18], separate)


def test_seeded_draws_keep_their_numbers(checkpoint: pathlib.Path) -> None:
    """Quantiles saved when each series still ran alone stay reproducible."""
    model = toto1.toto1_quantiles(checkpoint, num_samples=19, seed=5)
    output = model(*_panel(), freq="D").prediction.to_numpy().reshape(12, 3)
    expected = [
        [1.02204165, 3.11374593, 5.20070581],
        [0.77347093, 2.96152568, 4.40627451],
        [2.66758447, 4.13309669, 5.62118645],
        [2.21335406, 4.07047272, 5.09754543],
    ]
    np.testing.assert_allclose(output[[0, 5, 6, 11]], expected, rtol=1e-5)


def _staggered(count: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds daily series of 1 to `count` values that end together."""
    dates = pd.date_range("2025", periods=count + 6)
    values = np.random.default_rng(3).normal(50.0, 5.0, (count, count))
    order = np.random.default_rng(4).permutation(count)
    history = pd.concat(
        pd.DataFrame(
            {
                "unique_id": f"s{index:02d}",
                "ds": dates[start:count],
                "y": values[index, start:],
            }
        )
        for index, start in enumerate(order)
    )
    keys = pd.MultiIndex.from_product(
        [history["unique_id"].unique(), dates[count:]],
        names=["unique_id", "ds"],
    )
    return history.reset_index(drop=True), keys.to_frame(index=False)


@pytest.mark.parametrize("samples", [None, 19])
def test_a_batch_equals_separate_series(
    checkpoint, samples, monkeypatch
) -> None:
    """A series ignores its neighbors and the padding before its start."""
    history, future = _staggered(18)
    if samples is None:
        # A model named by its ID also takes all lengths in one call.
        monkeypatch.setattr(
            pytest.importorskip("huggingface_hub"),
            "snapshot_download",
            lambda **_: checkpoint,
        )
        model = hub_model("toto1", "Datadog/Toto-Open-Base-1.0")
    else:
        model = toto1.toto1_quantiles(checkpoint, num_samples=samples)
    parts = [
        model(rows, future[future["unique_id"] == name], freq="D")
        for name, rows in history.groupby("unique_id")
    ]
    with mock.patch.object(
        _toto1_network.Network,
        "predict",
        autospec=True,
        side_effect=_toto1_network.Network.predict,
    ) as predict:
        together = model(history, future, freq="D")
    alone = pd.concat(parts, ignore_index=samples is not None)
    pd.testing.assert_frame_equal(together, alone, rtol=1e-6)
    if samples is None:
        # Two batches of up to 16 series with two patches each.
        assert predict.call_count == 4


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("samples", [None, 19])
def test_long_forecasts_read_each_patch_once(
    checkpoint, joint, samples
) -> None:
    """Keeping earlier patches changes the work but not the forecast."""
    history, _ = _panel()
    dates = pd.date_range("2025-01-14", periods=18)
    future = pd.DataFrame(
        {"unique_id": np.repeat(["a", "b"], 18), "ds": np.tile(dates, 2)}
    )
    if samples is None:
        model = toto1.toto1_model(checkpoint, joint=joint)
    else:
        model = toto1.toto1_quantiles(
            checkpoint, joint=joint, num_samples=samples
        )
    memory, network = _toto1_network.Memory, _toto1_network.Network
    whole = network.predict

    def forget(self, values, prefix, _):
        return whole(self, values, prefix)

    with mock.patch.object(network, "predict", forget):
        expected = model(history, future, freq="D")
    with mock.patch.object(
        memory, "extend", autospec=True, side_effect=memory.extend
    ) as extend:
        result = model(history, future, freq="D")
    sizes = [call.args[3].size(2) for call in extend.call_args_list]
    assert sizes[0] == 4 and set(sizes[1:]) == {1}
    pd.testing.assert_frame_equal(result, expected, rtol=1e-6)


@pytest.mark.parametrize("joint", [False, True])
def test_long_history_keeps_its_latest_steps(checkpoint, joint) -> None:
    """Only the 4,096 steps that the published model knows are read."""
    dates = pd.date_range("2025", periods=4106, freq="h")
    history = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 4100),
            "ds": np.tile(dates[:4100], 2),
            "y": np.random.default_rng(1).normal(4.0, 1.0, 8200),
        }
    )
    keys = pd.MultiIndex.from_product(
        [["a", "b"], dates[4100:]], names=["unique_id", "ds"]
    )
    future = keys.to_frame(index=False)
    model = toto1.toto1_model(checkpoint, joint=joint)
    recent = history[history["ds"] >= dates[4]]
    pd.testing.assert_frame_equal(
        model(history, future, freq="h"), model(recent, future, freq="h")
    )


def test_different_first_dates(checkpoint: pathlib.Path) -> None:
    """A predictor accepts them. Joint attention needs one calendar."""
    history, future = _staggered(18)
    long = history.groupby("unique_id")["ds"].transform("size") >= 8
    predictor = Predictor(4).fit(
        history[long], {"toto": toto1.toto1_model(checkpoint)}, windows=1
    )
    assert len(predictor.predict()) == 4 * 11
    joint = toto1.toto1_model(checkpoint, joint=True)
    with pytest.raises(ValueError, match="start on the same date"):
        joint(history, future, freq="D")


def test_small_units(checkpoint: pathlib.Path) -> None:
    """The network's own constant doesn't drown changes far below 1."""
    history, future = _panel()
    model = toto1.toto1_model(checkpoint)
    results = [
        model(history.assign(y=history["y"] * unit), future, freq="D")[
            "prediction"
        ]
        / unit
        for unit in (30, 0.01)
    ]
    np.testing.assert_allclose(results[1], results[0], rtol=1e-2)


def test_invalid_inputs(checkpoint: pathlib.Path) -> None:
    history, future = _panel()
    with pytest.raises(ValueError, match="known covariates"):
        toto1.toto1_model(checkpoint)(
            history.assign(x=1), future.assign(x=2), freq="D"
        )
    path = checkpoint / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["output_distribution_kwargs"]["k_components"] = 1
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="mixture size"):
        toto1.toto1_model(checkpoint)(history, future, freq="D")
    config["num_layers"] = 3
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible"):
        toto1.toto1_model(checkpoint)(history, future, freq="D")
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="configuration"):
        toto1.toto1_model(checkpoint)(history, future, freq="D")


def test_full_memory(checkpoint: pathlib.Path) -> None:
    """A full device is reported as that and not as wrong weights."""
    network = _toto1_network.Network
    predict = network.predict

    def limited(self, history, *args):
        """Has memory for two patches at a time."""
        if history.size(-1) > 8:
            raise RuntimeError("out of memory")
        return predict(self, history, *args)

    with mock.patch.object(network, "predict", limited):
        with pytest.raises(RuntimeError, match="out of memory"):
            toto1.toto1_model(checkpoint)(*_panel(), freq="D")


def test_error_messages() -> None:
    with pytest.raises(ValueError, match="boolean"):
        toto1.toto1_model(joint=1)
    with pytest.raises(ValueError, match="revision"):
        toto1.toto1_model(revision="main")
    with pytest.raises(ValueError, match="num_samples"):
        toto1.toto1_quantiles(num_samples=1)
    with pytest.raises(ValueError, match="seed"):
        toto1.toto1_quantiles(seed=True)
    model = toto1.toto1_model()
    history, future = _panel()
    with mock.patch("importlib.import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match="toto1"):
            model(history, future, freq="D")
