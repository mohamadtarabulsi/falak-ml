# SPDX-License-Identifier: SUL-1.0
"""Exercises TimesFM boundaries without installing optional dependencies."""

import json
import pathlib
from unittest import mock

import pandas as pd
import pytest

from falak_ml.forecast import timesfm


def _panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds a small single-series forecast request."""
    rows = pd.DataFrame(
        {
            "unique_id": "x",
            "ds": pd.date_range("2022", periods=6),
            "y": range(6),
        }
    )
    return rows.iloc[:4], rows.iloc[4:].drop(columns="y")


@pytest.mark.parametrize(
    "options, message",
    [
        ({"checkpoint": "google/timesfm-2.5-200m-pytorch"}, "pathlib.Path"),
        ({"checkpoint": pathlib.Path("."), "revision": "a" * 40}, "local"),
        ({"revision": "main"}, "commit"),
        ({"quantiles": None}, "required"),
        ({"quantiles": [0, 1]}, "strictly"),
        ({"quantiles": [0.1, 0.1]}, "distinct"),
        ({"device": "gpu"}, "device"),
        ({"batch_size": 0}, "positive"),
        ({"truncate_negative": "no"}, "boolean"),
    ],
)
def test_options(options: dict, message: str) -> None:
    """Rejects bad settings before importing a provider or fetching files."""
    with pytest.raises(ValueError, match=message):
        timesfm.timesfm_quantiles(**options)


def test_input_boundary() -> None:
    """Blocks future targets and shifted or incomplete forecast grids."""
    history, future = _panel()
    predict = timesfm.timesfm_model()
    with pytest.raises(ValueError, match="Only history"):
        predict(history, future.assign(y=0.0), freq="D")
    with pytest.raises(ValueError, match="regular"):
        predict(history, future.iloc[1:], freq="D")


def test_dependencies() -> None:
    """Provides an install hint and checks CUDA before any download."""
    history, future = _panel()
    with mock.patch("importlib.import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match=r"falak-ml\[timesfm\]"):
            timesfm.timesfm_model()(history, future, freq="D")
    torch = mock.Mock()
    torch.cuda.is_available.return_value = False
    with mock.patch("importlib.import_module", return_value=torch):
        with pytest.raises(ValueError, match="CUDA is unavailable"):
            timesfm.timesfm_model(device="cuda")(history, future, freq="D")


def _config(path: pathlib.Path, **updates) -> None:
    """Writes metadata for a loader that stops before weight assignment."""
    config = {
        "model_type": "timesfm2_5",
        "architectures": ["TimesFm2_5ModelForPrediction"],
        **updates,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize("revision", [None, "b" * 40])
def test_checkpoint_loading(
    tmp_path: pathlib.Path, revision: str | None
) -> None:
    """Pins safetensors and rejects incomplete weights."""
    history, future = _panel()
    _config(tmp_path)
    (tmp_path / "model.safetensors").touch()
    torch, provider, hub = mock.Mock(), mock.Mock(), mock.Mock()
    hub.snapshot_download.return_value = str(tmp_path)
    load = provider.TimesFm2_5ModelForPrediction.from_pretrained
    load.return_value = (None, {"missing_keys": ["projection"]})
    with mock.patch(
        "importlib.import_module", side_effect=[torch, provider, hub]
    ):
        with pytest.raises(ValueError, match="Weights"):
            timesfm.timesfm_model(revision=revision)(history, future, freq="D")
    hub.snapshot_download.assert_called_once_with(
        repo_id="google/timesfm-2.5-200m-transformers",
        revision=revision or "5a9806b9b291fad9233b5249d88263f1846304d3",
        allow_patterns=["config.json", "model.safetensors"],
        token=False,
    )
    load.assert_called_once_with(
        tmp_path,
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
    )


def test_checkpoint_restrictions(tmp_path: pathlib.Path) -> None:
    """Skips pickle weights, configuration redirects and external modules."""
    history, future = _panel()
    provider = mock.Mock()
    forecast = timesfm.timesfm_model(tmp_path)
    with mock.patch("importlib.import_module", return_value=provider):
        _config(tmp_path)
        (tmp_path / "pytorch_model.bin").touch()
        with pytest.raises(ValueError, match="safetensors"):
            forecast(history, future, freq="D")
        (tmp_path / "model.safetensors").touch()
        for update in (
            {"configuration_files": []},
            {"architectures": ["Other"]},
            {"auto_map": {}},
            {"quantization_config": {}},
            {"model_type": "timesfm"},
        ):
            _config(tmp_path, **update)
            with pytest.raises(ValueError, match="plain"):
                forecast(history, future, freq="D")
        _config(tmp_path)
        (tmp_path / "adapter_config.json").touch()
        with pytest.raises(ValueError, match="plain"):
            forecast(history, future, freq="D")
    provider.TimesFm2_5ModelForPrediction.from_pretrained.assert_not_called()
