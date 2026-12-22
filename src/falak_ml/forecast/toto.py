# SPDX-License-Identifier: SUL-1.0
"""Forecasts individual series or a joint panel with Datadog Toto 2.0."""

from collections import abc
import functools
import importlib
import json
import pathlib
import re
import threading
from typing import Any
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _toto_context
from falak_ml.forecast import _validation
from falak_ml.forecast.chronos import _RNG_LOCK

_DEFAULT = "Datadog/Toto-2.0-4m"
REVISIONS = {
    _DEFAULT: "8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9",
    "Datadog/Toto-2.0-22m": "685e4ae3e2be8d8998025e53dd98e7fdcb296a89",
    "Datadog/Toto-2.0-313m": "a7bab288f5e95f8606f8306f86659357e1c001ef",
    "Datadog/Toto-2.0-1B": "1604e1a5242884fb9848f88c4ced14f4dc62d9d3",
    "Datadog/Toto-2.0-2.5B": "51a2812bbe449437c01b79c0e425ed578f335f5b",
}
_DECILES = [index / 10 for index in range(1, 10)]
_FILES = ("config.json", "model.safetensors")


def _provider() -> Any:
    """Loads Toto while allowing the standard GluonTS JSON backend."""
    with warnings.catch_warnings():
        # GluonTS recommends optional accelerators even for local inference.
        warnings.filterwarnings(
            "ignore",
            message=r"Using `json`-module for json-handling\. Consider",
            category=UserWarning,
            module=r"^gluonts\.json$",
        )
        return importlib.import_module("toto2")


def _resolve(
    checkpoint: str | pathlib.Path, revision: str | None
) -> tuple[str | pathlib.Path, str | None]:
    """Pins an official weight set or accepts a trusted local directory."""
    if isinstance(checkpoint, pathlib.Path):
        if revision is not None:
            raise ValueError("A local checkpoint cannot take a revision.")
        return checkpoint.resolve(), None
    if not isinstance(checkpoint, str) or checkpoint not in REVISIONS:
        raise ValueError("Expected a Toto 2.0 ID or a local pathlib.Path.")
    if revision is None:
        return checkpoint, REVISIONS[checkpoint]
    if not isinstance(revision, str) or not re.fullmatch(
        "[a-f0-9]{40}", revision
    ):
        raise ValueError("Expected a 40-character lowercase commit revision.")
    return checkpoint, revision


def _load(
    checkpoint: str | pathlib.Path, revision: str | None, device: str
) -> tuple[Any, Any]:
    """Instantiates the provider architecture from a single safetensors file."""
    try:
        provider = _provider()
        torch = importlib.import_module("torch")
        tensors = importlib.import_module("safetensors.torch")
    except ImportError as exc:
        raise ImportError(
            "Install falak-ml[toto] on Python 3.12 or newer."
        ) from exc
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
    if not all((folder / name).is_file() for name in _FILES):
        raise ValueError("Toto requires config.json and model.safetensors.")
    raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    try:
        config = provider.Toto2ModelConfig(**raw)
    except TypeError as exc:
        raise ValueError("Expected a Toto 2.0 configuration.") from exc
    if (
        not isinstance(config.patch_size, int)
        or config.patch_size < 2
        or 768 % config.patch_size
        or config.num_output_patches != 1
    ):
        raise ValueError("Unsupported Toto patch configuration.")
    with _RNG_LOCK, torch.random.fork_rng(devices=[]):
        model = provider.Toto2Model(config)
    tensors.load_model(model, str(folder / "model.safetensors"), strict=True)
    return torch, model.to(device=device, dtype=torch.float32).eval()


def _windows(
    panel: _regression_features.Panel,
    first: np.ndarray,
    rows: np.ndarray,
    patch: int,
    covariates: bool,
) -> dict[str, _toto_context.Window]:
    """Cuts one batch to the patches that its longest series fills."""
    width = panel.targets.shape[1]
    first = first[rows]
    begin = width + (first.min() - width) // patch * patch
    windows = {
        "target": _toto_context.window(panel.targets[rows], first, begin)
    }
    if covariates:
        known = panel.known[rows].transpose(0, 2, 1)
        windows["known_dynamic"] = _toto_context.window(known, first, begin)
    return windows


def _inputs(
    torch: Any,
    device: str,
    windows: dict[str, _toto_context.Window],
    joint: bool,
) -> dict[str, Any]:
    """Builds one batch with the names that the provider expects."""
    data = {}
    for name, window in windows.items():
        if np.any(np.abs(window.values) > np.finfo(np.float32).max):
            raise ValueError("Toto inputs must fit in float32.")
        batch = 1 if joint else len(window.values)
        shape = (batch, -1, window.values.shape[-1])
        data[name] = torch.tensor(
            window.values.reshape(shape), dtype=torch.float32, device=device
        )
        data[f"{name}_mask"] = torch.tensor(
            window.seen.reshape(shape), device=device
        )
        key = "series_ids" if name == "target" else f"{name}_series_ids"
        data[key] = torch.zeros(
            data[name].shape[:-1], dtype=torch.long, device=device
        )
    return data


def _forecast(
    torch: Any,
    model: Any,
    panel: _regression_features.Panel,
    columns: list[int],
    *,
    joint: bool,
    covariates: bool,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Returns forecasts in series, lead and quantile order."""
    count, width = panel.targets.shape
    patch = model.config.patch_size
    first = np.isnan(panel.targets).sum(axis=1)
    # The provider marks the last context patch as fully observed.
    if first.max() > width - patch:
        raise ValueError(f"Toto needs at least {patch} released observations.")
    first = _toto_context.starts(first, width, patch)
    groups = _checkpoint_forecast.batches(first, count if joint else batch_size)
    results = []
    for rows in groups:
        windows = _windows(panel, first, rows, patch, covariates)
        inputs = _inputs(torch, device, windows, joint)
        patches = inputs["target_mask"].unflatten(-1, (-1, patch))
        output = model.forecast(
            inputs,
            horizon=panel.horizon,
            decode_block_size=768,
            has_missing_values=not bool(patches.any(-1).all()),
        )
        expected = (len(_DECILES), *inputs["series_ids"].shape, panel.horizon)
        if tuple(output.shape) != expected:
            raise ValueError("Unexpected Toto forecast shape.")
        values = output[columns].cpu().numpy()
        results.append(values.reshape(len(columns), -1, panel.horizon))
    forecasts = np.concatenate(results, axis=1).transpose(1, 2, 0)
    if not np.isfinite(forecasts).all():
        raise ValueError("Toto returned non-finite predictions.")
    return forecasts[np.argsort(np.concatenate(groups))]


def toto_quantiles(
    checkpoint: str | pathlib.Path = _DEFAULT,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    joint: bool = False,
    covariates: bool = False,
) -> abc.Callable[..., pd.DataFrame]:
    """Builds a Toto 2.0 quantile forecaster for series that end together.

    Series can start on different dates. Each needs a value on every step from
    its own start.

    Args:
        checkpoint: Official Datadog Toto 2.0 model ID or local directory.
        quantiles: Distinct deciles from 0.1 through 0.9.
        revision: Optional full commit overriding the pinned Hub revision.
        device: Either "cpu" or "cuda".
        batch_size: Maximum independent series per batch.
        joint: Model all IDs as channels of one series. Ignores batch_size.
        covariates: Supply all known columns as additional dynamic channels.

    Returns:
        A callable accepting history, future and keyword freq. It emits
        one row per future key and quantile in the requested order.
    """
    checkpoint, revision = _resolve(checkpoint, revision)
    levels = _validation.levels(quantiles)
    if levels is None or not set(levels).issubset(_DECILES):
        raise ValueError("Choose Toto deciles 0.1, 0.2, ..., 0.9.")
    columns = [_DECILES.index(level) for level in levels]
    batch_size = _validation.positive(batch_size, "batch_size")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("Expected device 'cpu' or 'cuda'.")
    if not isinstance(joint, bool) or not isinstance(covariates, bool):
        raise ValueError("joint and covariates must be booleans.")

    # The provider reuses a mutable decoding cache across long forecasts.
    lock = threading.Lock()

    @functools.cache
    def load() -> tuple[Any, Any]:
        return _load(checkpoint, revision, device)

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Forecasts the full requested horizon including reporting delays."""
        panel = _regression_features.padded_panel(
            history, future, freq, use_known=covariates
        )
        if covariates and not panel.known.shape[-1]:
            raise ValueError("Expected at least one known covariate.")
        with lock:
            torch, model = load()
            forecasts = _forecast(
                torch,
                model,
                panel,
                columns,
                joint=joint,
                covariates=covariates,
                batch_size=batch_size,
                device=device,
            )
        ordered = forecasts.reshape(len(future), -1)[
            np.argsort(panel.keys.index)
        ]
        rows = np.repeat(np.arange(len(future)), len(levels))
        result = future[["unique_id", "ds"]].iloc[rows].reset_index(drop=True)
        result["quantile"] = np.tile(levels, len(future))
        result["prediction"] = ordered.ravel()
        return result

    return predict


def toto_model(
    checkpoint: str | pathlib.Path = _DEFAULT,
    *,
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    joint: bool = False,
    covariates: bool = False,
) -> abc.Callable[..., pd.DataFrame]:
    """Builds a median forecaster for run() with toto_quantiles options."""
    median = toto_quantiles(
        checkpoint,
        quantiles=(0.5,),
        revision=revision,
        device=device,
        batch_size=batch_size,
        joint=joint,
        covariates=covariates,
    )

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns one median prediction per requested future row."""
        points = median(history, future, freq=freq).drop(columns="quantile")
        return points.set_axis(future.index)

    return predict
