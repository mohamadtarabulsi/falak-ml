# SPDX-License-Identifier: SUL-1.0
"""Checks direct Toto 2.0 forecasts against a real, offline test network."""

import dataclasses
import json
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import finetune_toto, finetuned_model
from falak_ml.forecast import finetuned_quantiles
from falak_ml.forecast import panel, Predictor, probabilistic, toto
from falak_ml.forecast._refine_heads import _toto2_output
from falak_ml.forecast.toto import _provider

try:
    _PROVIDER = _provider()
except ModuleNotFoundError as error:
    if error.name != "toto2":
        raise
    pytest.skip(
        "Toto 2 requires Python 3.12 or newer.", allow_module_level=True
    )
_TORCH = pytest.importorskip("torch")
_WEIGHTS = pytest.importorskip("safetensors.torch")
_HUB = pytest.importorskip("huggingface_hub")


@pytest.fixture(name="network")
def _network(tmp_path: pathlib.Path):
    """Saves one tiny network for reference and adapter inference."""
    config = _PROVIDER.Toto2ModelConfig(
        patch_size=4,
        d_model=16,
        num_heads=2,
        num_layers=2,
        layer_group_size=2,
        num_variate_layers_per_group=1,
        variate_layer_first=False,
        residual_attn_ratio=1.0,
    )
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(1)
        model = _PROVIDER.Toto2Model(config).eval()
    (tmp_path / "config.json").write_text(
        json.dumps(dataclasses.asdict(config)), encoding="utf-8"
    )
    _WEIGHTS.save_model(model, str(tmp_path / "model.safetensors"))
    return model


def _rows(length: int = 12) -> pd.DataFrame:
    """Builds two daily histories and a known promotion schedule."""
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], length),
            "ds": np.tile(pd.date_range("2025", periods=length), 2),
            "y": np.arange(2 * length, dtype=float),
            "promo": np.arange(2 * length) % 3,
        }
    )


def _reference(
    network, data: pd.DataFrame, joint: bool, covariates: bool, horizon: int
) -> np.ndarray:
    """Invokes Toto with nine observations padded to three patches."""
    batch = 1 if joint else 2
    ids = _TORCH.zeros((batch, 2 // batch), dtype=_TORCH.long)

    def pad(values, width):
        padded = _TORCH.zeros(*ids.shape, width + 3)
        padded[..., 3:] = _TORCH.tensor(values.reshape(batch, -1, width))
        mask = _TORCH.ones_like(padded, dtype=_TORCH.bool)
        mask[..., :3] = False
        return padded, mask

    target, mask = pad(data.groupby("unique_id").head(9).y.to_numpy(), 9)
    inputs = dict(target=target, target_mask=mask, series_ids=ids)
    if covariates:
        promo, mask = pad(data.promo.to_numpy(), 9 + horizon)
        inputs.update(
            known_dynamic=promo,
            known_dynamic_mask=mask,
            known_dynamic_series_ids=ids,
        )
    result = network.forecast(
        inputs, horizon=horizon, decode_block_size=768, has_missing_values=False
    )
    return result.reshape(9, 2 * horizon).T.numpy()


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("covariates", [True, False])
def test_provider_parity(network, tmp_path, joint, covariates) -> None:
    """Checks joint inference, masked padding and restoration of key order."""
    data = _rows(14)
    expected = _reference(network, data, joint, covariates, 5)
    history = data.groupby("unique_id").head(9).sample(frac=1, random_state=89)
    future = data.drop(history.index).drop(columns="y").iloc[::-1]
    future.index = [7] * len(future)
    levels = [0.9, 0.5, 0.1]
    options = dict(checkpoint=tmp_path, joint=joint, covariates=covariates)
    forecast = toto.toto_quantiles(**options, quantiles=levels)
    state = _TORCH.random.get_rng_state()
    result = forecast(history, future, freq="D")
    points = toto.toto_model(**options)(history, future, freq="D")
    assert _TORCH.equal(state, _TORCH.random.get_rng_state())
    keys = ["unique_id", "ds"]
    pd.testing.assert_frame_equal(points[keys], future[keys])
    pd.testing.assert_frame_equal(
        result[keys],
        future[keys].iloc[np.repeat(np.arange(10), 3)].reset_index(drop=True),
    )
    assert result["quantile"].tolist() == levels * 10
    np.testing.assert_array_equal(
        result.prediction, expected[::-1, [8, 4, 0]].ravel()
    )
    np.testing.assert_array_equal(points.prediction, expected[::-1, 4])


def _staggered() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Starts the second series eight steps after the first."""
    data = _rows(26).drop(index=range(26, 34))
    history = data.groupby("unique_id").head(21)
    history = history[history["ds"] < pd.Timestamp("2025-01-22")]
    return history, data.drop(history.index).drop(columns="y")


@pytest.mark.usefixtures("network")
@pytest.mark.parametrize("covariates", [True, False])
def test_unequal_starts_match_separate_forecasts(tmp_path, covariates) -> None:
    """A longer neighbor in the batch cannot change a shorter series."""
    history, future = _staggered()
    assert history["unique_id"].value_counts().tolist() == [21, 13]
    forecast = toto.toto_quantiles(tmp_path, covariates=covariates)
    together = forecast(history, future, freq="D")
    alone = [
        forecast(rows, future[future["unique_id"] == name], freq="D")
        for name, rows in history.groupby("unique_id")
    ]
    pd.testing.assert_frame_equal(
        together, pd.concat(alone, ignore_index=True), rtol=1e-5
    )


def test_joint_unequal_starts_mask_the_missing_steps(network, tmp_path) -> None:
    """Channels keep their dates, with the steps before a start unobserved."""
    history, future = _staggered()
    target = _TORCH.zeros((1, 2, 24))
    mask = _TORCH.zeros_like(target, dtype=_TORCH.bool)
    for row, (_, rows) in enumerate(history.groupby("unique_id")):
        values = _TORCH.tensor(rows["y"].to_numpy(), dtype=_TORCH.float32)
        target[0, row, -len(rows) :] = values
        mask[0, row, -len(rows) :] = True
    ids = _TORCH.zeros((1, 2), dtype=_TORCH.long)
    expected = network.forecast(
        dict(target=target, target_mask=mask, series_ids=ids), horizon=5
    )
    result = toto.toto_model(tmp_path, joint=True)(history, future, freq="D")
    np.testing.assert_allclose(
        result["prediction"], expected[4].numpy().ravel(), rtol=1e-5
    )


@pytest.mark.usefixtures("network")
def test_backtest_with_unequal_starts(tmp_path) -> None:
    """The public runner accepts the panel and series below one patch."""
    history, _ = _staggered()
    models = {"toto": toto.toto_quantiles(tmp_path, quantiles=(0.5,))}
    rows = probabilistic(history, models, horizon=2, windows=2)
    assert rows.groupby("unique_id").size().tolist() == [4, 4]
    short = history.drop(index=range(34, 44))
    assert short["unique_id"].value_counts().tolist() == [21, 3]
    rows = probabilistic(short, models, horizon=2, windows=1)
    assert rows.groupby("unique_id").size().tolist() == [2, 2]


@pytest.mark.usefixtures("network")
@pytest.mark.parametrize("covariates", [True, False])
def test_long_history_keeps_its_latest_steps(tmp_path, covariates) -> None:
    """Only the 4,096 steps that the published models know are read."""
    data = _rows(4106)
    dates = data["ds"].unique()
    # The second series starts later and keeps all its values.
    data = data.drop(index=range(4106, 8192))
    history, future = data[data["ds"] < dates[4100]], data[
        data["ds"] >= dates[4100]
    ].drop(columns="y")
    forecast = toto.toto_quantiles(tmp_path, covariates=covariates)
    recent = history[history["ds"] >= dates[4]]
    assert recent["unique_id"].value_counts().tolist() == [4096, 14]
    pd.testing.assert_frame_equal(
        forecast(history, future, freq="D"), forecast(recent, future, freq="D")
    )


@pytest.mark.usefixtures("network")
def test_reporting_delay(tmp_path) -> None:
    """Later observations cannot affect predictions across a release gap."""
    origin = pd.Timestamp("2025-01-11")
    data = _rows()
    data["available_at"] = np.tile(pd.date_range("2025-01-03", periods=12), 2)
    data["known_at"] = data.ds.min()
    forecast = toto.toto_model(tmp_path, batch_size=1, covariates=True)

    def predict():
        plan = panel.prepare(data, known=("promo",))
        history, future = plan.window(origin, 2)
        assert history.ds.max() == pd.Timestamp("2025-01-08")
        assert len(future) == 8
        return forecast(history, future, freq="D")

    result = predict()
    data.loc[data.available_at >= origin, "y"] = -10000
    pd.testing.assert_frame_equal(result, predict())


@pytest.mark.usefixtures("network")
@pytest.mark.parametrize("revision", [None, "1" * 40])
def test_pinned_download_and_reuse(tmp_path, revision) -> None:
    """Checks the immutable default and explicit revision override."""
    data = _rows()
    history, future = panel.prepare(data).window(pd.Timestamp("2025-01-10"), 3)
    forecast = toto.toto_model(revision=revision)
    with mock.patch.object(
        _HUB, "snapshot_download", return_value=tmp_path
    ) as get:
        first = forecast(history, future, freq="D")
        pd.testing.assert_frame_equal(
            first, forecast(history, future, freq="D")
        )
        # A recipe with other settings shares the weights.
        toto.toto_quantiles(revision=revision)(history, future, freq="D")
    get.assert_called_once_with(
        repo_id="Datadog/Toto-2.0-4m",
        revision=revision or "8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9",
        allow_patterns=["config.json", "model.safetensors"],
        token=False,
    )


@pytest.mark.usefixtures("network")
@pytest.mark.parametrize("scale, level", [(1e-12, 0), (1e18, 0), (1, 1e9)])
def test_units(tmp_path, scale, level) -> None:
    """The unit of a table changes its forecasts by that unit only."""
    history, future = panel.prepare(_rows(20)).window(
        pd.Timestamp("2025-01-16"), 5
    )
    forecast = toto.toto_model(tmp_path)
    expected = forecast(history, future, freq="D")["prediction"]
    history = history.assign(y=history["y"] * scale + level)
    result = forecast(history, future, freq="D")["prediction"]
    np.testing.assert_allclose((result - level) / scale, expected, atol=0.05)


@pytest.mark.usefixtures("network")
def test_gaps(tmp_path) -> None:
    """A gap in a daily cycle gets the values of the day before."""
    data = _rows(120)
    data["ds"] = np.tile(pd.date_range("2025", periods=120, freq="h"), 2)
    data["y"] = np.sin(data["ds"].dt.hour / 12 * np.pi)
    lost = data.drop(index=range(100, 110))
    models = {"toto": toto.toto_model(tmp_path)}
    results = [
        Predictor(4, freq="h", max_gap=10).fit(rows, models=models, windows=1)
        for rows in (data, lost)
    ]
    first, second = (item.predict()["prediction"] for item in results)
    np.testing.assert_allclose(first, second, atol=1e-5)


@pytest.mark.usefixtures("network")
def test_input_and_device_errors(tmp_path) -> None:
    """Rejects infinite targets and unavailable CUDA."""
    plan = panel.prepare(_rows())
    history, future = plan.window(pd.Timestamp("2025-01-10"), 3)
    forecast = toto.toto_model(tmp_path)
    with pytest.raises(ValueError, match="finite"):
        forecast(history.assign(y=np.inf), future, freq="D")
    with mock.patch.object(_TORCH.cuda, "is_available", return_value=False):
        with pytest.raises(ValueError, match="CUDA"):
            toto.toto_model(tmp_path, device="cuda")(history, future, freq="D")


def test_bad_checkpoint(network, tmp_path) -> None:
    """Refuses malformed metadata, incompatible patches and pickle weights."""
    window = panel.prepare(_rows()).window(pd.Timestamp("2025-01-10"), 3)
    forecast = toto.toto_model(tmp_path)
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="configuration"):
        forecast(*window, freq="D")
    raw = dataclasses.asdict(network.config)
    raw["patch_size"] = 5
    config.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="patch"):
        forecast(*window, freq="D")
    (tmp_path / "model.safetensors").rename(tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="model.safetensors"):
        forecast(*window, freq="D")


@pytest.mark.usefixtures("network")
def test_output_validation(tmp_path) -> None:
    """No partial or non-finite predictions reach scoring."""
    window = panel.prepare(_rows()).window(pd.Timestamp("2025-01-10"), 3)
    forecast = toto.toto_model(tmp_path)
    with mock.patch.object(_PROVIDER.Toto2Model, "forecast") as run:
        run.return_value = _TORCH.zeros(2, 3)
        with pytest.raises(ValueError, match="shape"):
            forecast(*window, freq="D")
        run.return_value = _TORCH.full((9, 2, 1, 3), float("nan"))
        with pytest.raises(ValueError, match="finite"):
            forecast(*window, freq="D")


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("covariates", [True, False])
def test_training_parity(network, joint, covariates) -> None:
    """The differentiable path uses the provider's decoding alignment."""
    data = _rows(15)
    expected = _reference(network, data, joint, covariates, 6)
    batch = 1 if joint else 2
    x = _TORCH.tensor(data.y.to_numpy(), dtype=_TORCH.float32).view(
        batch, -1, 15
    )[..., :9]
    known = None
    if covariates:
        known = _TORCH.tensor(data.promo.to_numpy(), dtype=x.dtype).view(
            batch, -1, 1, 15
        )
    raw, loc, scale = _toto2_output(_TORCH, network, x, 6, known)
    predictions = (raw.sinh() * scale + loc).sort(dim=0).values
    assert predictions.requires_grad
    np.testing.assert_allclose(
        predictions.detach().numpy().reshape(9, -1).T,
        expected,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("joint, scope", [(True, "full"), (False, "head")])
def test_finetune_toto(network, tmp_path, joint, scope) -> None:
    """Trains, saves and restores joint or independent forecasts offline."""
    data = _rows(32)
    data["known_at"] = data.ds - pd.Timedelta(10, "D")
    origin = pd.Timestamp("2025-01-26")
    known = ("promo",)
    options = dict(
        origin=origin,
        known=known,
        horizon=6,
        joint=joint,
        scope=scope,
        context_length=9,
        steps=2,
        batch_size=2,
        learning_rate=0.005,
    )
    fit = finetune_toto(data, tmp_path / "fit", checkpoint=tmp_path, **options)
    weights = fit / "weights"
    trained = _WEIGHTS.load_file(weights / "model.safetensors")
    changed = [
        key
        for key, value in network.named_parameters()
        if not _TORCH.equal(value, trained[key])
    ]
    assert any(key.startswith("output_head.") for key in changed)
    assert any(key.startswith("transformer.") for key in changed) == (
        scope == "full"
    )
    plan = panel.prepare(data, known=known)
    window = plan.window(origin, 6)
    mode = dict(joint=joint, covariates=True)
    expected = toto.toto_model(weights, **mode)(*window, freq="D")
    original = toto.toto_model(tmp_path, **mode)(*window, freq="D")
    predicted = finetuned_model(fit)(*window, freq="D")
    pd.testing.assert_frame_equal(predicted, expected)
    assert not predicted.prediction.equals(original.prediction)
    quantiles = (0.9, 0.1, 0.5)
    bands = finetuned_quantiles(fit, quantiles=quantiles)
    direct = toto.toto_quantiles(weights, quantiles=quantiles, **mode)
    pd.testing.assert_frame_equal(
        bands(*window, freq="D"), direct(*window, freq="D")
    )
    resumed = finetune_toto(
        data, tmp_path / "resumed", checkpoint=fit, **options
    )
    assert not finetuned_model(resumed)(*window, freq="D").prediction.equals(
        predicted.prediction
    )


@pytest.mark.usefixtures("network")
def test_training_limits(tmp_path) -> None:
    """A single training block must have enough context for the first patch."""
    options = dict(steps=1, batch_size=1, checkpoint=tmp_path)
    with pytest.raises(ValueError, match="768"):
        finetune_toto(_rows(800), tmp_path / "too-long", horizon=769, **options)
    with pytest.raises(ValueError, match="4 context"):
        finetune_toto(_rows(), tmp_path / "too-short", horizon=9, **options)
