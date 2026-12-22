# SPDX-License-Identifier: SUL-1.0
"""Uses the authors' TiRex and TiRex 2 networks for panel forecasts."""

from collections import abc
import functools
import hashlib
import importlib
import io
import json
import pathlib
import re
from typing import Any

import numpy as np

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _pretrained_inputs
from falak_ml.forecast import _validation

_FIRST = "NX-AI/TiRex"
_SECOND = "NX-AI/TiRex-2"
# The original TiRex asks for its license each time, so no archive holds it.
REVISIONS = {_SECOND: "352636173653592b6dceb3fbeee9224ca97952a9"}
_DIGEST = "b8c3f5a036c63272ce4b91c00187e26922a394cb6cb49d4e16db070ad0422314"


def _provider(name: str, device: str) -> tuple[Any, Any]:
    """Checks the optional runtime before fetching weights."""
    try:
        torch = importlib.import_module("torch")
        provider = importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"Install falak-ml[{name}].") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select device='cpu'.")
    return torch, provider


def _load_first(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    device: str,
    sha256: str,
) -> tuple[Any, Any]:
    """Authenticates the exact bytes passed to the restricted torch loader."""
    torch, provider = _provider("tirex", device)
    folder = _checkpoint_forecast.directory(
        checkpoint, revision, ("model.ckpt",)
    )
    data = (folder / "model.ckpt").read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("TiRex checkpoint SHA-256 mismatch.")
    payload = torch.load(
        io.BytesIO(data), weights_only=True, map_location="cpu"
    )
    model = provider.TiRexZero("torch", **payload["hyper_parameters"])
    model.on_load_checkpoint(payload)
    model.load_state_dict(payload["state_dict"], strict=True)
    return torch, model.to(device).eval()


def _load_second(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    device: str,
) -> tuple[Any, Any, Any, list[float]]:
    """Loads the safetensors release without arbitrary activation imports."""
    torch, provider = _provider("tirex2", device)
    folder = _checkpoint_forecast.directory(checkpoint, revision)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("act_func") not in (
        "torch.nn.SiLU",
        "SiLU",
    ):
        raise ValueError("Expected SiLU in the TiRex 2 config.")
    precision = torch.get_float32_matmul_precision()
    try:
        model = provider.load_model(folder, device=device)
    finally:
        if torch.get_float32_matmul_precision() != precision:
            torch.set_float32_matmul_precision(precision)
    return torch, provider, model, config["quantiles"]


def _columns(grid: list[float], levels: np.ndarray) -> list[int]:
    """Maps requested probabilities to the corresponding network outputs."""
    if not all(q in grid for q in levels):
        raise ValueError(f"Use quantiles from the checkpoint grid {grid}.")
    return [grid.index(q) for q in levels]


def _first(
    loaded: tuple[Any, Any],
    panel: _pretrained_inputs.Inputs,
    levels: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    """Forecasts each target independently using TiRex."""
    if panel.known.shape[2]:
        raise ValueError(
            "TiRex requires target-only input. For known features use TiRex 2."
        )
    torch, model = loaded
    columns = _columns(model.config.quantiles, levels)
    forecasts, _ = model.forecast(
        context=torch.tensor(panel.targets, dtype=torch.float32),
        prediction_length=panel.horizon,
        output_type="numpy",
        batch_size=batch_size,
    )
    # The network trains each level by itself, so its raw levels can cross.
    return np.sort(forecasts, axis=2)[:, :, columns]


def _variates(torch: Any, matrix: np.ndarray) -> Any:
    """Stacks the columns of all series as variates over time."""
    if not matrix.shape[2]:
        return None
    rows = matrix.transpose(0, 2, 1).reshape(-1, matrix.shape[1])
    return torch.tensor(rows, dtype=torch.float32)


def _second(
    loaded: tuple[Any, Any, Any, list[float]],
    panel: _pretrained_inputs.Inputs,
    levels: np.ndarray,
    *,
    batch_size: int,
    joint: bool,
) -> np.ndarray:
    """Builds TiRex 2 queries, each with its own history and forecast inputs."""
    torch, provider, model, grid = loaded
    columns = _columns(grid, levels)
    limit = model.model.future_len
    if panel.horizon > limit:
        raise ValueError(
            f"TiRex 2 forecasts at most {limit} steps, but {panel.horizon} "
            "were requested. A reporting delay counts as extra steps."
        )
    count = len(panel.targets)
    width = count if joint else 1
    queries = []
    for first in range(0, count, width):
        group = slice(first, first + width)
        # A series starts at its own first date, not at that of the panel.
        begin = np.isfinite(panel.targets[group]).any(axis=0).argmax()
        target, past, known = (
            _variates(torch, matrix[group, begin:])
            for matrix in (panel.targets[..., None], panel.past, panel.known)
        )
        queries.append(provider.TimeseriesType(target, past, known))
    output = model.forecast(
        queries,
        prediction_length=panel.horizon,
        output_type="numpy",
        batch_size=batch_size,
    )
    return np.concatenate(output)[:, columns, :].transpose(0, 2, 1)


def tirex_quantiles(
    checkpoint: str | pathlib.Path = _FIRST,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    acknowledge_license: bool = False,
    revision: str | None = None,
    sha256: str = _DIGEST,
    device: str = "cpu",
    batch_size: int = 32,
) -> Forecaster:
    """Builds an independent TiRex forecast callable for target-only histories.

    Args:
        checkpoint: Original TiRex model ID or a trusted local directory.
        quantiles: Distinct probabilities from the checkpoint grid.
        acknowledge_license: Set True after confirming eligibility for use.
        revision: Optional full commit overriding the pinned Hub revision.
        sha256: Expected digest of model.ckpt from a trusted source.
        device: Either "cpu" or "cuda".
        batch_size: Maximum number of series per inference batch.

    Returns:
        A callable producing one forecast per future key and quantile.
    """
    checkpoint, revision = _checkpoint_forecast.source(
        checkpoint,
        revision,
        {_FIRST: "43ebaaff068c1390785c387b3e5178df3f4c92ca"},
    )
    if acknowledge_license is not True:
        raise ValueError(
            f"Review https://huggingface.co/{_FIRST}/blob/main/LICENSE and "
            "set acknowledge_license=True only for eligible use."
        )
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Expected a lowercase SHA-256 digest.")
    batch_size = _validation.positive(batch_size, "batch_size")
    return _checkpoint_forecast.predictors(
        functools.partial(_load_first, checkpoint, revision, device, sha256),
        functools.partial(_first, batch_size=batch_size),
        quantiles,
        device,
        _pretrained_inputs.Reads(starts=True),
    )


def tirex_model(
    checkpoint: str | pathlib.Path = _FIRST,
    *,
    acknowledge_license: bool = False,
    revision: str | None = None,
    sha256: str = _DIGEST,
    device: str = "cpu",
    batch_size: int = 32,
) -> Forecaster:
    """Uses tirex_quantiles settings to return just the median."""
    return _checkpoint_forecast.point(
        tirex_quantiles(
            checkpoint,
            quantiles=(0.5,),
            acknowledge_license=acknowledge_license,
            revision=revision,
            sha256=sha256,
            device=device,
            batch_size=batch_size,
        )
    )


def tirex2_quantiles(
    checkpoint: str | pathlib.Path = _SECOND,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    joint: bool = False,
) -> Forecaster:
    """Builds a TiRex 2 forecaster with optional known future covariates.

    Args:
        checkpoint: Official TiRex 2 model ID or a trusted local directory.
        quantiles: Distinct probabilities from the checkpoint grid.
        revision: Optional full commit overriding the pinned Hub revision.
        device: Either "cpu" or "cuda".
        batch_size: Provider batch size.
        joint: Group all series and their known features into a single query.

    Returns:
        A callable producing one forecast per future key and quantile.
    """
    checkpoint, revision = _checkpoint_forecast.source(
        checkpoint, revision, REVISIONS
    )
    if not isinstance(joint, bool):
        raise ValueError("joint must be a boolean.")
    batch_size = _validation.positive(batch_size, "batch_size")
    return _checkpoint_forecast.predictors(
        functools.partial(_load_second, checkpoint, revision, device),
        functools.partial(_second, joint=joint, batch_size=batch_size),
        quantiles,
        device,
        _pretrained_inputs.Reads(starts=True, past=True),
    )


def tirex2_model(
    checkpoint: str | pathlib.Path = _SECOND,
    *,
    revision: str | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    joint: bool = False,
) -> Forecaster:
    """Uses tirex2_quantiles settings to return just the median."""
    return _checkpoint_forecast.point(
        tirex2_quantiles(
            checkpoint,
            quantiles=(0.5,),
            revision=revision,
            device=device,
            batch_size=batch_size,
            joint=joint,
        )
    )
