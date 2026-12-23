# SPDX-License-Identifier: SUL-1.0
"""Checks the Chronos loading boundary without model downloads."""

import json
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _chronos_source
from falak_ml.forecast import chronos


def _panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Provides a complete daily panel."""
    history = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2022", periods=6),
            "y": range(6),
        }
    )
    return history.iloc[:4], history.iloc[4:].drop(columns="y")


def _checkpoint(folder: pathlib.Path, **updates) -> None:
    """Creates a configuration and placeholder weights for loader tests."""
    config = dict(
        chronos_config=dict(
            tokenizer_class="MeanScaleUniformBins", model_type="seq2seq"
        ),
        model_type="t5",
        architectures=["T5ForConditionalGeneration"],
    )
    config.update(updates)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "model.safetensors").touch()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"checkpoint": "unlisted/chronos"}, "Unknown Chronos model 'unlisted"),
        ({"checkpoint": pathlib.Path("."), "revision": "0" * 40}, "local"),
        ({"revision": "main"}, "commit"),
        ({"quantiles": None}, "required"),
        ({"quantiles": [0.5, 0.5]}, "distinct"),
        ({"quantiles": [0, 1]}, "strictly"),
        ({"seed": True}, "seed"),
        ({"seed": 2**63}, "seed"),
        ({"batch_size": 0}, "batch_size"),
        ({"num_samples": 1.5}, "num_samples"),
        ({"device": "tpu"}, "device"),
        ({"covariates": 1}, "boolean"),
        ({"cross_learning": "yes"}, "boolean"),
        ({"fast": 1}, "fast must be boolean"),
    ],
)
def test_options(options: dict, message: str) -> None:
    """Invalid configurations fail before imports or network access."""
    with pytest.raises(ValueError, match=message):
        chronos.chronos_quantiles(**options)


@pytest.mark.parametrize("name", ["chronos-2", "chronos-bolt-small"])
def test_copies_by_autogluon_point_to_the_supported_name(name: str) -> None:
    match = f"Use 'amazon/{name}', the original name"
    with pytest.raises(ValueError, match=match):
        chronos.chronos_quantiles(f"autogluon/{name}")


def test_unknown_names_list_the_supported_ones() -> None:
    with pytest.raises(ValueError, match=r"folder as a pathlib\.Path") as error:
        chronos.chronos_model("models/chronos")
    names = str(error.value).split("names: ")[1].rstrip(".").split(", ")
    assert names == list(_chronos_source.REVISIONS)


def test_input_boundary() -> None:
    """Only accepts a regular grid with targets restricted to history."""
    history, future = _panel()
    forecast = chronos.chronos_model()
    with pytest.raises(ValueError, match="Only history"):
        forecast(history, future.assign(y=999), freq="D")
    with pytest.raises(ValueError, match="regular"):
        forecast(history, future.iloc[1:], freq="D")
    with pytest.raises(ValueError, match="finite"):
        forecast(history.assign(y=float("inf")), future, freq="D")
    with pytest.raises(ValueError, match="known or past inputs"):
        chronos.chronos_model(covariates=True)(history, future, freq="D")


def test_missing_extras() -> None:
    """The core install can construct a model without importing a provider."""
    history, future = _panel()
    forecast = chronos.chronos_model()
    with mock.patch("importlib.import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match=r"falak-ml\[chronos\]"):
            forecast(history, future, freq="D")


def test_cpu_only() -> None:
    """Rejects an unavailable device before downloading weights."""
    history, future = _panel()
    torch = mock.Mock()
    torch.cuda.is_available.return_value = False
    with mock.patch.object(
        _chronos_source, "dependencies", return_value=(None, torch)
    ):
        with pytest.raises(ValueError, match="CUDA is unavailable"):
            chronos.chronos_model(device="cuda")(history, future, freq="D")


def test_half_precision_needs_hardware_support() -> None:
    """Emulated 16-bit arithmetic would be slower than 32 bits."""
    torch = mock.Mock()
    torch.cuda.is_bf16_supported.return_value = True
    assert _chronos_source.half_precision(torch, "cuda")
    for found in (True, False):
        # pylint: disable-next=protected-access
        torch.cpu._is_avx512_bf16_supported.return_value = found
        assert _chronos_source.half_precision(torch, "cpu") is found
    # Older versions of torch can't tell, so the weights stay at 32 bits.
    torch.cpu = object()
    assert not _chronos_source.half_precision(torch, "cpu")


def test_pinned_loading(tmp_path: pathlib.Path) -> None:
    """Only fetches config and safe weights at an immutable commit."""
    _checkpoint(tmp_path)
    provider, hub = mock.Mock(), mock.Mock()
    hub.snapshot_download.return_value = str(tmp_path)
    checkpoint = _chronos_source.DEFAULT
    revision = _chronos_source.resolve(checkpoint, None)
    assert revision == "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
    assert _chronos_source.resolve(checkpoint, "b" * 40) == "b" * 40
    with mock.patch("importlib.import_module", return_value=hub):
        family, pipeline = _chronos_source.load(
            provider, checkpoint, revision, "cpu"
        )
    hub.snapshot_download.assert_called_once_with(
        repo_id=checkpoint,
        revision=revision,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "generation_config.json",
        ],
        token=False,
    )
    loader = provider.BaseChronosPipeline.from_pretrained
    loader.assert_called_once_with(
        tmp_path,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
        device_map="cpu",
    )
    assert family == "ChronosPipeline"
    assert pipeline is loader.return_value


def _load_with(version: str | None, folder: pathlib.Path) -> mock.Mock:
    """Loads a local checkpoint through a package of the given version."""
    provider = mock.Mock()
    if version is not None:
        provider.__version__ = version
    _chronos_source.load(provider, folder, None, "cpu")
    return provider.BaseChronosPipeline.from_pretrained


def test_old_package_for_new_checkpoint(tmp_path: pathlib.Path) -> None:
    """Names both versions, as Transformers would blame itself instead."""
    three = dict(
        chronos_pipeline_class="Chronos3Pipeline",
        model_type="chronos3",
        architectures=["Chronos3Model"],
    )
    _checkpoint(tmp_path, **three)
    needed = "chronos-forecasting 3.0.0 or newer, but 2.3.2 is installed"
    with pytest.raises(ImportError, match=needed) as caught:
        _load_with("2.3.2", tmp_path)
    assert "Install 'falak-ml[chronos]'" in str(caught.value)
    # Later releases, development builds and copies without a version run.
    for version in ("3.0.0", "3.1.0.dev0", "10.0.0", "unknown", None):
        _load_with(version, tmp_path).assert_called_once()


@pytest.mark.parametrize(
    "family, architecture",
    [
        ("ChronosPipeline", "T5ForConditionalGeneration"),
        ("ChronosBoltPipeline", "ChronosBoltModelForForecasting"),
        ("Chronos2Pipeline", "Chronos2Model"),
    ],
)
def test_old_package_for_old_checkpoint(
    tmp_path: pathlib.Path, family: str, architecture: str
) -> None:
    """Version 2 reads every family that it was released with."""
    _checkpoint(
        tmp_path, chronos_pipeline_class=family, architectures=[architecture]
    )
    _load_with("2.3.2", tmp_path).assert_called_once()


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"auto_map": {}}, "plain"),
        ({"configuration_files": ["alternative.json"]}, "plain"),
        ({"quantization_config": {}}, "plain"),
        ({"chronos_pipeline_class": "CustomPipeline"}, "pipeline"),
        ({"model_type": "llama"}, "architecture"),
        ({"architectures": ["CustomModel"]}, "architecture"),
        ({"chronos_config": {"tokenizer_class": "custom"}}, "tokenizer"),
    ],
)
def test_unsupported_configuration(
    tmp_path: pathlib.Path, updates: dict, message: str
) -> None:
    """Does not send unsupported configurations to the provider."""
    _checkpoint(tmp_path, **updates)
    with pytest.raises(ValueError, match=message):
        _chronos_source.inspect_checkpoint(tmp_path)


def test_no_pickle_or_adapters(tmp_path: pathlib.Path) -> None:
    """Rejects unsafe fallbacks and adapter redirects before loading."""
    (tmp_path / "pytorch_model.bin").touch()
    (tmp_path / "config.json").touch()
    with pytest.raises(ValueError, match="safetensors"):
        _chronos_source.inspect_checkpoint(tmp_path)
    _checkpoint(tmp_path)
    (tmp_path / "adapter_config.json").touch()
    with pytest.raises(ValueError, match="plain"):
        _chronos_source.inspect_checkpoint(tmp_path)


@pytest.mark.parametrize(
    "samples, limit, sizes",
    [
        (100, 32, [3, 3, 2]),
        (7, 32, [8]),
        (7, 5, [5, 3]),
        (1000, 32, [1] * 8),
    ],
)
def test_sample_paths_per_batch(samples: int, limit: int, sizes: list) -> None:
    """Chronos-T5 follows at most 320 sample paths at once, in input order."""
    pytest.importorskip("chronos")
    seen = []

    def draw(batch, *, prediction_length, quantile_levels, num_samples):
        assert num_samples == samples
        seen.append(len(batch))
        shape = (len(batch), prediction_length, len(quantile_levels))
        return batch[:, -1:, None].expand(shape), None

    provider = mock.Mock(model_prediction_length=8, model_context_length=24)
    provider.predict_quantiles = draw
    history, future = (
        pd.concat(
            [rows.assign(unique_id=f"s{index}") for index in range(8)],
            ignore_index=True,
        )
        for rows in _panel()
    )
    history["y"] = np.arange(len(history))
    model = chronos.chronos_model(num_samples=samples, batch_size=limit)
    with mock.patch.object(
        _chronos_source, "load", return_value=("ChronosPipeline", provider)
    ):
        result = model(history, future, freq="D")
    assert seen == sizes
    last = history.groupby("unique_id")["y"].last()
    np.testing.assert_allclose(
        result["prediction"], result["unique_id"].map(last)
    )
