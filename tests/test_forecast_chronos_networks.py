# SPDX-License-Identifier: SUL-1.0
"""Compares all four Chronos families with the provider on real networks."""

import importlib
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _adapt_targets
from falak_ml.forecast import _chronos_source
from falak_ml.forecast import adapt
from falak_ml.forecast import chronos
from falak_ml.forecast import panel

_PROVIDER = pytest.importorskip("chronos")
_TORCH = importlib.import_module("torch")
_TRANSFORMERS = importlib.import_module("transformers")
_LEVELS = [0.9, 0.1, 0.5]


def _t5(family: str, args: dict):
    """Creates small sample-based and direct-output T5 models."""
    if family == "bolt":
        config = _TRANSFORMERS.T5Config(
            **args,
            chronos_pipeline_class="ChronosBoltPipeline",
            chronos_config=dict(
                context_length=24,
                prediction_length=8,
                input_patch_size=4,
                input_patch_stride=4,
                quantiles=[i / 10 for i in range(1, 10)],
            ),
        )
        bolt = importlib.import_module("chronos.chronos_bolt")
        return bolt.ChronosBoltModelForForecasting(config)
    config = _TRANSFORMERS.T5Config(
        **args,
        chronos_config=dict(
            tokenizer_class="MeanScaleUniformBins",
            tokenizer_kwargs={"low_limit": -5.0, "high_limit": 5.0},
            context_length=24,
            prediction_length=8,
            n_tokens=32,
            n_special_tokens=2,
            pad_token_id=0,
            eos_token_id=1,
            use_eos_token=True,
            model_type="seq2seq",
            num_samples=4,
            temperature=1.0,
            top_k=10,
            top_p=1.0,
        ),
    )
    return _TRANSFORMERS.T5ForConditionalGeneration(config)


def tiny_network(family: str):
    """Builds a tiny network using only provider implementations."""
    args = dict(
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        dropout_rate=0.0,
        vocab_size=32,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    if family in ("t5", "bolt"):
        return _t5(family, args)
    if family == "2":
        core = importlib.import_module("chronos.chronos2.config")
        config = core.Chronos2CoreConfig
        model = _PROVIDER.Chronos2Model
    else:
        config = _PROVIDER.Chronos3Config
        model = _PROVIDER.Chronos3Model
    return model(
        config(
            **args,
            chronos_config=dict(
                context_length=24,
                input_patch_size=4,
                input_patch_stride=4,
                output_patch_size=4,
                max_output_patches=2,
                quantiles=[0.1, 0.5, 0.9],
                use_reg_token=True,
            ),
            chronos_pipeline_class=f"Chronos{family}Pipeline",
        )
    )


def example_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Makes two series with longer histories than the context window."""
    rows = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 30),
            "ds": np.tile(pd.date_range("2021", periods=30, freq="MS"), 2),
            "y": np.arange(60),
            "price": np.sin(np.arange(60)),
        }
    )
    future = rows.groupby("unique_id").tail(3)
    return rows.drop(future.index), future.drop(columns="y")


def provider_prediction(
    folder: pathlib.Path,
    family: str,
    history: pd.DataFrame,
    future: pd.DataFrame,
) -> np.ndarray:
    """Calls provider APIs independently using the known chronological grid."""
    pipeline = _PROVIDER.BaseChronosPipeline.from_pretrained(
        folder,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
        device_map="cpu",
    )
    _TORCH.default_generator.manual_seed(5)
    values = history.y.to_numpy(np.float32).reshape(2, -1)[:, -24:]
    kwargs = dict(prediction_length=3, quantile_levels=list(_LEVELS))
    if family in ("t5", "bolt"):
        if family == "t5":
            kwargs["num_samples"] = 7
        quantiles, _ = pipeline.predict_quantiles(
            _TORCH.from_numpy(values), **kwargs
        )
        return quantiles.numpy()
    if family == "3":
        kwargs["trend_differencing"] = True
    past = history.price.to_numpy(np.float32).reshape(2, -1)[:, -24:]
    known = future.price.to_numpy(np.float32).reshape(2, -1)
    quantiles, _ = pipeline.predict_quantiles(
        [
            {
                "target": values[i],
                "past_covariates": {"price": past[i]},
                "future_covariates": {"price": known[i]},
            }
            for i in range(2)
        ],
        cross_learning=True,
        batch_size=4,
        unrolled_quantiles=[0.1, 0.5, 0.9],
        **kwargs,
    )
    return _TORCH.cat(quantiles).numpy()


@pytest.mark.parametrize("family", ["t5", "bolt", "2", "3"])
def test_provider_parity(tmp_path: pathlib.Path, family: str) -> None:
    """Checks every cell, repeated calls, shuffled keys and random state."""
    history, future = example_panel()
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(123)
        tiny_network(family).save_pretrained(tmp_path)
        expected = provider_prediction(tmp_path, family, history, future)
    options = dict(
        covariates=family in ("2", "3"),
        cross_learning=family in ("2", "3"),
        num_samples=7,
        seed=5,
        batch_size=4,
    )
    forecast = chronos.chronos_quantiles(tmp_path, quantiles=_LEVELS, **options)
    point = chronos.chronos_model(tmp_path, **options)
    state = _TORCH.random.get_rng_state()
    history = history.sample(frac=1, random_state=22)
    future = future.iloc[::-1]
    predicted = forecast(history, future, freq="MS")
    pd.testing.assert_frame_equal(
        predicted, forecast(history, future, freq="MS")
    )
    actual = point(history, future, freq="MS")
    assert _TORCH.equal(state, _TORCH.random.get_rng_state())
    keys = ["unique_id", "ds"]
    pd.testing.assert_frame_equal(actual[keys], future[keys])
    pd.testing.assert_frame_equal(
        predicted[keys],
        future[keys].iloc[np.repeat(np.arange(6), 3)].reset_index(drop=True),
    )
    assert predicted["quantile"].tolist() == _LEVELS * 6
    ordered = expected.reshape(6, 3)[::-1]
    np.testing.assert_allclose(predicted["prediction"], ordered.ravel())
    np.testing.assert_allclose(actual["prediction"], ordered[:, 2])


@pytest.mark.parametrize("supported", [True, False])
def test_fast_reads_each_series_once(tmp_path, monkeypatch, supported) -> None:
    """Skips the mirrored pass and uses 16 bits only where they run natively."""
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(7)
        tiny_network("3").save_pretrained(tmp_path)
    monkeypatch.setattr(_chronos_source, "half_precision", lambda *_: supported)
    history, future = example_panel()
    options = dict(quantiles=_LEVELS, cross_learning=True)
    actual = chronos.chronos_quantiles(tmp_path, fast=True, **options)(
        history, future, freq="MS"
    )
    pipeline = _PROVIDER.BaseChronosPipeline.from_pretrained(
        tmp_path, dtype=_TORCH.bfloat16 if supported else _TORCH.float32
    )
    values = history.y.to_numpy(np.float32).reshape(2, 1, -1)[:, :, -24:]
    expected, _ = pipeline.predict_quantiles(
        [{"target": value[0]} for value in values],
        prediction_length=3,
        quantile_levels=list(_LEVELS),
        unrolled_quantiles=[0.1, 0.5, 0.9],
        cross_learning=True,
        trend_differencing=True,
        symmetric_averaging=False,
    )
    expected = _TORCH.cat(expected).float().numpy().ravel()
    np.testing.assert_allclose(actual["prediction"], expected, rtol=1e-6)
    full = chronos.chronos_quantiles(tmp_path, **options)
    full = full(history, future, freq="MS")
    assert not np.allclose(actual["prediction"], full["prediction"])


@pytest.mark.parametrize("freq", ["D", "h"])
def test_trends_match_frame_method(tmp_path: pathlib.Path, freq: str) -> None:
    """Differences trending series only at daily or coarser frequencies."""
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(3)
        tiny_network("3").save_pretrained(tmp_path)
    rows = example_panel()[0].drop(columns="price")
    rows["ds"] = np.tile(pd.date_range("2024", periods=27, freq=freq), 2)
    future = rows.groupby("unique_id").tail(3).drop(columns="y")
    history = rows.drop(future.index)
    actual = chronos.chronos_quantiles(tmp_path, cross_learning=True)(
        history, future, freq=freq
    )
    pipeline = _PROVIDER.BaseChronosPipeline.from_pretrained(tmp_path)
    expected = pipeline.predict_df(
        history,
        id_column="unique_id",
        timestamp_column="ds",
        target="y",
        prediction_length=3,
        quantile_levels=[0.1, 0.5, 0.9],
        unrolled_quantiles=[0.1, 0.5, 0.9],
    )
    np.testing.assert_allclose(
        actual["prediction"],
        expected[["0.1", "0.5", "0.9"]].to_numpy().ravel(),
        rtol=1e-5,
    )


def test_bolt_restrictions(tmp_path: pathlib.Path) -> None:
    """Rejects unsupported features, clipped quantiles and oversized windows."""
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(0)
        tiny_network("bolt").save_pretrained(tmp_path)
    history, future = example_panel()
    for name in ("covariates", "cross_learning"):
        model = chronos.chronos_model(tmp_path, **{name: True})
        with pytest.raises(ValueError, match="require Chronos-2"):
            model(history, future, freq="MS")
    quantiles = chronos.chronos_quantiles(tmp_path, quantiles=[0.05, 0.95])
    with pytest.raises(ValueError, match="trained range"):
        quantiles(history, future, freq="MS")
    model = chronos.chronos_model(tmp_path, batch_size=1)
    withheld = history.groupby("unique_id").tail(9)
    with pytest.raises(ValueError, match="length of 8"):
        model(
            history.drop(withheld.index),
            withheld.drop(columns="y"),
            freq="MS",
        )
    expected = chronos.chronos_model(tmp_path)(history, future, freq="MS")
    np.testing.assert_allclose(
        model(history, future, freq="MS")["prediction"],
        expected["prediction"],
        rtol=2e-5,
        atol=2e-5,
    )


def test_released_window(tmp_path: pathlib.Path) -> None:
    """Forecasts a publication gap and discards unreleased labels."""
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(0)
        tiny_network("2").save_pretrained(tmp_path)
    history, _ = example_panel()
    history["available_at"] = history["ds"] + pd.offsets.MonthBegin(1)
    prepared = panel.prepare(history.drop(columns="price"), freq="MS")
    origin = prepared.next_date
    released, grid = prepared.window(origin, 2)
    forecast = chronos.chronos_model(tmp_path)
    assert len(grid) == 6
    expected = forecast(released, grid, freq="MS")
    history.loc[history["available_at"] >= origin, "y"] = 99999
    changed = panel.prepare(history.drop(columns="price"), freq="MS")
    actual = forecast(*changed.window(origin, 2), freq="MS")
    pd.testing.assert_frame_equal(actual, expected)
    assert len(actual[actual.ds >= origin]) == 4
    with pytest.raises(ValueError, match="float32"):
        forecast(released.assign(y=1.0e45), grid, freq="MS")


@pytest.mark.parametrize(
    "family, shape, message",
    [
        ("Chronos2Pipeline", (1, 3, 1), "series"),
        ("ChronosBoltPipeline", (2, 3, 2), "forecast shape"),
        ("ChronosBoltPipeline", (2, 3, 1), "non-finite"),
    ],
)
def test_provider_errors(family: str, shape: tuple, message: str) -> None:
    """Rejects missing series, extra levels and nonfinite model outputs."""
    provider = mock.Mock(
        model_prediction_length=8,
        model_context_length=24,
        quantiles=[0.5],
    )
    estimate = _TORCH.full(shape, float("nan"))
    if family == "Chronos2Pipeline":
        estimate = [estimate]
    provider.predict_quantiles.return_value = estimate, None
    with mock.patch.object(
        _chronos_source, "load", return_value=(family, provider)
    ):
        with pytest.raises(ValueError, match=message):
            chronos.chronos_model()(*example_panel(), freq="MS")


def _reference_step(family: str, source: pathlib.Path, horizon: int):
    """Runs one direct provider loss update on the only eligible window."""
    base = _PROVIDER.BaseChronosPipeline.from_pretrained(
        source, use_safetensors=True, local_files_only=True
    )
    model = base.model if family == "bolt" else base.model.model
    model.train()
    optimizer = _TORCH.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=0.01
    )
    series = _TORCH.arange(2 * horizon, dtype=_TORCH.float32).reshape(1, -1)
    context, target = series.split(horizon, dim=1)
    if family == "bolt":
        loss = model(context=context, target=target).loss
    else:
        tokens, mask, scale = base.tokenizer.context_input_transform(context)
        size = base.model_prediction_length
        padded = _TORCH.zeros(1, size)
        padded[:, :horizon] = target
        labels, _ = base.tokenizer.label_input_transform(padded, scale)
        if horizon < size:
            labels = labels[:, :horizon]
        loss = model(input_ids=tokens, attention_mask=mask, labels=labels).loss
    loss.backward()
    _TORCH.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return model


@pytest.mark.parametrize(
    ("family", "horizon"), [("bolt", 3), ("t5", 3), ("t5", 8)]
)
def test_target_only_update(tmp_path, family, horizon) -> None:
    """Compares every fitted parameter with independent teacher forcing."""
    source = tmp_path / "base"
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(9)
        network = tiny_network(family)
        network.save_pretrained(source)
    # Reserve future values and withhold the final historical sample. Both
    # must be outside the training window for the expected update to match.
    dates = pd.date_range("2020", periods=3 * horizon)
    data = pd.DataFrame(dict(ds=dates, y=range(len(dates)), available_at=dates))
    origin = dates[2 * horizon + 1]
    data.loc[2 * horizon :, "y"] = -1234
    data.loc[2 * horizon, "available_at"] = origin
    result = adapt.finetune_chronos(
        data,
        tmp_path / "fit",
        origin=origin,
        checkpoint=source,
        horizon=horizon - 1,
        steps=1,
        batch_size=1,
        learning_rate=1e-3,
    )
    expected = _reference_step(family, source, horizon)
    actual = type(network).from_pretrained(result, use_safetensors=True)
    changed = False
    for initial, target, value in zip(
        network.parameters(),
        expected.parameters(),
        actual.parameters(),
        strict=True,
    ):
        _TORCH.testing.assert_close(target, value, atol=1e-7, rtol=1e-6)
        changed |= not _TORCH.equal(initial, value)
    assert changed
    history, future = panel.prepare(data).window(origin, horizon - 1)
    predict = chronos.chronos_quantiles(result)
    forecasts = predict(history, future, freq="D")
    assert forecasts.ds.nunique() == horizon
    assert np.isfinite(forecasts.prediction).all()


@pytest.mark.parametrize("family", ["bolt", "t5"])
def test_target_only_refits(tmp_path, family) -> None:
    """Fits a shared network to two series and checks reproducibility."""
    source = tmp_path / "base"
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(10)
        tiny_network(family).save_pretrained(source)
    history, future = example_panel()
    history.attrs["forecast_known_at"] = [history.ds.min()] * len(history)
    with pytest.raises(ValueError, match="requires Chronos-2"):
        adapt.finetuned_chronos_model(source, covariates=True)(
            history, future, freq="MS"
        )
    fit = adapt.finetuned_chronos_model(source, steps=2, batch_size=4)
    first = fit(history, future, freq="MS")
    assert len(first) == 6
    pd.testing.assert_frame_equal(first, fit(history, future, freq="MS"))


def test_nonfinite_update(tmp_path: pathlib.Path) -> None:
    """An invalid training loss must never publish a checkpoint."""
    source = tmp_path / "base"
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(2)
        tiny_network("t5").save_pretrained(source)
    output = tmp_path / "failed"
    data = example_panel()[0].drop(columns="price")
    with mock.patch.object(
        _adapt_targets,
        "_token_loss",
        return_value=_TORCH.tensor(float("nan")),
    ):
        with pytest.raises(ValueError, match="non-finite loss"):
            adapt.finetune_chronos(
                data, output, checkpoint=source, freq="MS", horizon=3, steps=1
            )
    assert not output.exists()
