# SPDX-License-Identifier: SUL-1.0
"""Runs Google TimesFM 2.5 directly through Transformers."""

from collections import abc
import functools
import importlib
import json
import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _validation

_MODEL = "google/timesfm-2.5-200m-transformers"
_COMMIT = "5a9806b9b291fad9233b5249d88263f1846304d3"
_FILES = ("config.json", "model.safetensors")


def _resolve(
    checkpoint: str | pathlib.Path, revision: str | None
) -> tuple[str | pathlib.Path, str | None]:
    """Accepts the official checkpoint at a fixed commit or a trusted path."""
    if isinstance(checkpoint, pathlib.Path):
        if revision is not None:
            raise ValueError("A local checkpoint cannot take a revision.")
        return checkpoint.resolve(), None
    if not isinstance(checkpoint, str) or checkpoint != _MODEL:
        raise ValueError(f"Expected {_MODEL} or a local pathlib.Path.")
    if revision is None:
        return checkpoint, _COMMIT
    if not isinstance(revision, str) or not re.fullmatch(
        "[a-f0-9]{40}", revision
    ):
        raise ValueError("Expected a 40-character lowercase commit revision.")
    return checkpoint, revision


def _inspect(folder: pathlib.Path) -> None:
    """Checks the architecture before loading any weights."""
    if not all((folder / name).is_file() for name in _FILES):
        raise ValueError("TimesFM requires config.json and model.safetensors.")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or config.get("model_type") != "timesfm2_5"
        or config.get("architectures") != ["TimesFm2_5ModelForPrediction"]
        or {"auto_map", "configuration_files", "quantization_config"}
        & config.keys()
        or (folder / "adapter_config.json").exists()
    ):
        raise ValueError("Expected a plain TimesFM 2.5 checkpoint.")


def _load(
    checkpoint: str | pathlib.Path, revision: str | None, device: str
) -> tuple[Any, Any]:
    """Obtains only the config and safetensors for the built-in model."""
    try:
        torch = importlib.import_module("torch")
        provider = importlib.import_module("transformers")
        model_class = provider.TimesFm2_5ModelForPrediction
    except (ImportError, AttributeError) as exc:
        raise ImportError("Install falak-ml[timesfm] for TimesFM 2.5.") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select device='cpu'.")
    if isinstance(checkpoint, pathlib.Path):
        folder = checkpoint
    else:
        hub = importlib.import_module("huggingface_hub")
        folder = pathlib.Path(
            hub.snapshot_download(
                repo_id=checkpoint,
                revision=revision,
                allow_patterns=list(_FILES),
                token=False,
            )
        )
    _inspect(folder)
    model, info = model_class.from_pretrained(
        folder,
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError("Weights do not match the TimesFM configuration.")
    return torch, model.to(device=device, dtype=torch.float32).eval()


def _infer(
    torch: Any,
    model: Any,
    panel: _regression_features.Panel,
    levels: np.ndarray,
    batch_size: int,
    truncate_negative: bool | None,
) -> np.ndarray:
    """Runs each series independently, using only released target values."""
    config = model.config
    if panel.horizon > config.horizon_length:
        raise ValueError(
            "Horizon including the reporting delay exceeds the checkpoint "
            f"prediction length of {config.horizon_length}."
        )
    trained = list(config.quantiles)
    if not set(levels).issubset(trained):
        raise ValueError(f"Choose quantiles from {trained}.")
    # The first output channel is separate from the trained quantile grid.
    columns = [1 + trained.index(level) for level in levels]
    patch = config.patch_length
    if (
        patch < 2
        or config.context_length < patch
        or config.context_length % patch
    ):
        raise ValueError("Expected a whole number of TimesFM input patches.")
    values = panel.targets[:, -config.context_length :]
    if np.any(np.abs(values) > np.finfo(np.float32).max):
        raise ValueError("TimesFM inputs must fit in float32.")
    targets = values.astype(np.float32, order="C")
    # Padding affects normalization. Use just enough patches for this history.
    context = ((targets.shape[1] + patch - 1) // patch) * patch
    batches = []
    with torch.inference_mode():
        for start in range(0, len(targets), batch_size):
            batch = torch.from_numpy(targets[start : start + batch_size])
            outputs = model(
                past_values=list(batch.to(model.device).unbind()),
                forecast_context_len=context,
                truncate_negative=False,
            ).full_predictions
            if tuple(outputs.shape) != (
                len(batch),
                config.horizon_length,
                len(trained) + 1,
            ):
                raise ValueError("Unexpected TimesFM forecast shape.")
            batches.append(outputs[:, : panel.horizon, columns].cpu().numpy())
    forecasts = np.concatenate(batches)
    if not np.isfinite(forecasts).all():
        raise ValueError("TimesFM returned non-finite predictions.")
    if truncate_negative is None:
        truncate_negative = config.infer_is_positive
    if truncate_negative:
        # Transformers checks the minimum across a whole batch. Apply the
        # rule per series so a negative neighbor cannot change a forecast.
        nonnegative = np.all(targets >= 0, axis=1)
        forecasts[nonnegative] = np.maximum(forecasts[nonnegative], 0)
    return forecasts


def timesfm_quantiles(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 8,
    truncate_negative: bool | None = None,
) -> Forecaster:
    """Builds a zero-shot quantile forecaster for dense, aligned panels.

    Args:
        checkpoint: Official Transformers model ID or local safetensors path.
        quantiles: Distinct levels from the model's trained quantile grid.
        revision: Optional full Hub commit overriding the pinned revision.
        device: Either "cpu" or "cuda".
        batch_size: Maximum number of series to forecast together.
        truncate_negative: Clamp forecasts at zero for nonnegative histories.
            None follows the checkpoint setting, applied per series.

    Returns:
        A callable taking history, future and keyword freq. It emits one row
        per future key and level in input order. Covariates are ignored.
    """
    checkpoint, revision = _resolve(checkpoint, revision)
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Quantiles are required.")
    batch_size = _validation.positive(batch_size, "batch_size")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("Expected device 'cpu' or 'cuda'.")
    if truncate_negative is not None and not isinstance(
        truncate_negative, bool
    ):
        raise ValueError("truncate_negative must be a boolean or None.")

    @functools.cache
    def load() -> tuple[Any, Any]:
        return _load(checkpoint, revision, device)

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Forecasts all requested leads, including any reporting delay."""
        panel = _regression_features.target_panel(history, future, freq)
        torch, model = load()
        values = _infer(
            torch, model, panel, levels, batch_size, truncate_negative
        )
        ordered = values.reshape(len(future), -1)[np.argsort(panel.keys.index)]
        rows = np.repeat(np.arange(len(future)), len(levels))
        result = future[["unique_id", "ds"]].iloc[rows].reset_index(drop=True)
        result["quantile"] = np.tile(levels, len(future))
        result["prediction"] = ordered.ravel()
        return result

    return predict


def timesfm_model(
    checkpoint: str | pathlib.Path = _MODEL,
    *,
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 8,
    truncate_negative: bool | None = None,
) -> Forecaster:
    """Builds a median forecaster for run() with timesfm_quantiles options."""
    median = timesfm_quantiles(
        checkpoint,
        quantiles=(0.5,),
        revision=revision,
        device=device,
        batch_size=batch_size,
        truncate_negative=truncate_negative,
    )

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns one median prediction per input row."""
        points = median(history, future, freq=freq).drop(columns="quantile")
        return points.set_axis(future.index)

    return predict
