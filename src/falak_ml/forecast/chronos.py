# SPDX-License-Identifier: SUL-1.0
"""Forecasts dense panels directly with Amazon Chronos checkpoints."""

from collections import abc
import dataclasses
import functools
import json
import pathlib
import threading
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _chronos_rounds
from falak_ml.forecast import _chronos_source
from falak_ml.forecast import _pretrained_weights
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _validation

# fork_rng changes process-wide state. Serialize calls across these factories.
_RNG_LOCK = threading.Lock()

# Sample paths of Chronos-T5 per batch, about 1.5 GB with the tiny model.
_PATHS = 320


def _check_fit_cutoff(
    checkpoint: str | pathlib.Path,
    history: pd.DataFrame,
    future: pd.DataFrame,
) -> dict[str, Any] | None:
    """Prevents a saved fit from leaking later observations into a backtest."""
    if not isinstance(checkpoint, pathlib.Path):
        return None
    manifest = checkpoint / "falak_fit.json"
    if not manifest.is_file():
        return None
    record = json.loads(manifest.read_text(encoding="utf-8"))
    history_end = pd.Timestamp(record["history_end"])
    origin = future.attrs.get("forecast_origin", future["ds"].min())
    fit_origin = record["origin"]
    if (
        pd.isna(history_end)
        or history["ds"].max() < history_end
        or (fit_origin is not None and origin < pd.Timestamp(fit_origin))
    ):
        raise ValueError("Forecast window precedes the checkpoint fit cutoff.")
    return record


def _as_float32(values: np.ndarray) -> np.ndarray:
    """Makes a private tensor buffer without overflowing during conversion."""
    if np.any(np.abs(values) > np.finfo(np.float32).max):
        raise ValueError("Chronos inputs must fit in float32.")
    return values.astype(np.float32, order="C")


def _inputs(
    panel: _regression_features.Panel,
    targets: np.ndarray,
    covariates: bool,
) -> list[dict[str, Any]]:
    """Separates released history from the complete future feature path."""
    starts = np.isfinite(targets).argmax(axis=1)
    items: list[dict[str, Any]] = [
        {"target": row[start:]}
        for row, start in zip(targets, starts, strict=True)
    ]
    if covariates:
        length = targets.shape[1] + panel.horizon
        features = _as_float32(panel.known[:, -length:])
        for item, start, matrix in zip(items, starts, features, strict=True):
            past, future = {}, {}
            for index, values in enumerate(matrix.T):
                past[str(index)] = values[start : -panel.horizon].copy()
                future[str(index)] = values[-panel.horizon :].copy()
            item.update(past_covariates=past, future_covariates=future)
    return items


def _observed(history: pd.DataFrame, targets: np.ndarray) -> np.ndarray:
    """Empties filled targets, since Chronos can read missing values."""
    filled = history.attrs.get("forecast_filled")
    if filled is None:
        return targets
    rows = history[["unique_id", "ds"]].assign(filled=filled)
    grid = rows.pivot(index="unique_id", columns="ds", values="filled")
    return np.where(grid.eq(True).to_numpy(), np.nan, targets)


def _devices(torch: Any, device: str) -> list[int]:
    """Lists the GPU whose random state a call must leave unchanged."""
    return [torch.cuda.current_device()] if device == "cuda" else []


def _load(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    device: str,
    *,
    fast: bool,
) -> tuple[str, Any]:
    """Loads a pipeline, in 16 bits if the caller and processor allow it."""
    provider, torch = _chronos_source.dependencies()
    options = {}
    if fast and _chronos_source.half_precision(torch, device):
        options["dtype"] = torch.bfloat16
    with _RNG_LOCK, torch.random.fork_rng(devices=_devices(torch, device)):
        return _chronos_source.load(
            provider, checkpoint, revision, device, **options
        )


def _daily(freq: str) -> bool:
    """Returns whether each step spans a day or longer."""
    return _frequencies.spacing(freq) >= pd.Timedelta(1, "D")


def _passes(cross_learning: bool | str, series: int) -> tuple[bool, ...]:
    """Lists the inference passes to average, with one for a single series."""
    if cross_learning == "both":
        return (False, True) if series > 1 else (False,)
    return (bool(cross_learning),)


def _joint_options(family: str, pipeline: Any, differences: bool, fast: bool):
    """Returns the inference options that only Chronos-2 and 3 accept."""
    options = {}
    # The provider checks its default deciles even for a single window.
    # Local models can have a smaller quantile grid.
    if not {q / 10 for q in range(1, 10)}.issubset(pipeline.quantiles):
        options["unrolled_quantiles"] = pipeline.quantiles
    if family == "Chronos3Pipeline":
        # The provider's data frame method also averages in a forecast of
        # the first differences for trending daily or coarser series.
        options["trend_differencing"] = differences
        if fast:
            # The default also forecasts each series upside down.
            options["symmetric_averaging"] = False
    return options


def _checked(estimates: list, shapes: list[tuple[int, ...]]) -> list:
    """Rejects provider output that can't be matched to the series."""
    if [tuple(item.shape) for item in estimates] != shapes:
        raise ValueError("Unexpected Chronos series or forecast shape.")
    return estimates


def _check_levels(levels: list[float], trained: list[float]) -> None:
    """Rejects quantiles that the provider would clip without an error."""
    if min(levels) < min(trained) or max(levels) > max(trained):
        raise ValueError(
            f"Requested quantiles {levels} exceed the trained range of "
            f"{min(trained)} to {max(trained)}. Choose levels inside it or a "
            "Chronos-3 checkpoint, which covers 0.001 to 0.999."
        )


def _infer(
    torch: Any,
    family: str,
    pipeline: Any,
    panel: _regression_features.Panel,
    levels: list[float],
    covariates: bool,
    cross_learning: bool,
    batch_size: int,
    num_samples: int,
    differences: bool,
    fast: bool,
) -> np.ndarray:
    """Adapts each provider pipeline's supported inputs and quantile output."""
    if family != "ChronosPipeline":
        _check_levels(levels, pipeline.quantiles)
    joint = family in ("Chronos2Pipeline", "Chronos3Pipeline")
    if not joint and (covariates or cross_learning):
        raise ValueError(
            "Covariates and cross-learning require Chronos-2 or Chronos-3."
        )
    targets = _as_float32(panel.targets[:, -pipeline.model_context_length :])
    options = dict(prediction_length=panel.horizon, quantile_levels=levels)
    shape = (panel.horizon, len(levels))
    if joint:
        estimates, _ = pipeline.predict_quantiles(
            _inputs(panel, targets, covariates),
            cross_learning=cross_learning,
            batch_size=batch_size,
            **options,
            **_joint_options(family, pipeline, differences, fast),
        )
        shapes = [(1, *shape)] * len(targets)
    else:
        if family == "ChronosPipeline":
            options["num_samples"] = num_samples
            # Every path keeps its own copy of the encoded history.
            batch_size = min(batch_size, max(1, _PATHS // num_samples))
        batches = [
            targets[start : start + batch_size]
            for start in range(0, len(targets), batch_size)
        ]
        estimates = [
            pipeline.predict_quantiles(torch.from_numpy(batch), **options)[0]
            for batch in batches
        ]
        shapes = [(len(batch), *shape) for batch in batches]
    result = torch.cat(_checked(estimates, shapes))
    values = result.detach().float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Chronos returned non-finite predictions.")
    return values


def chronos_quantiles(
    checkpoint: str | pathlib.Path = _chronos_source.DEFAULT,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    revision: str | None = None,
    device: str = "cpu",
    covariates: bool = False,
    cross_learning: bool | str = False,
    num_samples: int = 100,
    seed: int = 0,
    batch_size: int = 32,
    fast: bool = False,
) -> Forecaster:
    """Builds a zero-shot quantile forecaster with lazy checkpoint loading.

    Args:
        checkpoint: Official model ID or a trusted local safetensors directory.
        quantiles: Distinct probabilities, in the desired output order.
        revision: Optional full Hub commit overriding the pinned revision.
        device: Either "cpu" or "cuda".
        covariates: Include known numeric features for Chronos-2 or Chronos-3.
        cross_learning: Share information within batches for Chronos-2 or 3,
            or "both" to average the separate and shared forecasts.
        num_samples: Number of sample paths for original Chronos-T5.
        seed: Seed for sampling, restored to the same value on each call.
        batch_size: Provider batch size. Covariates count towards this limit.
            Chronos-T5 also stops at 320 sample paths per batch to limit
            memory, which is three series with 100 samples. One series
            always runs with all its paths.
        fast: Use 16-bit weights where the processor supports them, and skip
            the second, mirrored pass of Chronos-3. In 17 public tasks each
            step changed the average error by at most 0.1%.

    Returns:
        A callable taking history, future and keyword freq. Each requested
        row is repeated for each level with quantile and prediction columns.
    """
    revision = _chronos_source.resolve(checkpoint, revision)
    if isinstance(checkpoint, pathlib.Path):
        checkpoint = checkpoint.resolve()
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Quantiles are required.")
    probabilities = levels.tolist()
    batch_size = _validation.positive(batch_size, "batch_size")
    num_samples = _validation.positive(num_samples, "num_samples")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed < 2**63
    ):
        raise ValueError("Expected a nonnegative integer seed below 2**63.")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("Expected device 'cpu' or 'cuda'.")
    if not isinstance(covariates, bool):
        raise ValueError("covariates must be boolean.")
    if cross_learning != "both" and not isinstance(cross_learning, bool):
        raise ValueError("cross_learning must be boolean or 'both'.")
    if not isinstance(fast, bool):
        raise ValueError("fast must be boolean.")

    load = _pretrained_weights.Weights(
        functools.partial(_load, checkpoint, revision, device, fast=fast)
    )
    # A backtest repeats the horizon, so warn once per forecaster.
    warned: set[int] = set()

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Forecasts only from the supplied history and known future inputs."""
        panel = _regression_features.padded_panel(
            history, future, freq, use_known=covariates
        )
        panel = dataclasses.replace(
            panel, targets=_observed(history, panel.targets)
        )
        _check_fit_cutoff(checkpoint, history, future)
        if covariates and not panel.known.shape[-1]:
            raise ValueError("Expected known covariates in both panels.")
        _, torch = _chronos_source.dependencies()
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Select device='cpu'.")
        family, pipeline = load()
        if panel.horizon not in warned:
            warned.add(panel.horizon)
            _chronos_rounds.warn(
                panel.horizon, pipeline.model_prediction_length
            )
        devices = _devices(torch, device)
        with _RNG_LOCK, torch.random.fork_rng(devices=devices):
            torch.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            with torch.inference_mode(), _chronos_rounds.quiet(family):
                values = np.mean(
                    [
                        _infer(
                            torch,
                            family,
                            pipeline,
                            panel,
                            probabilities,
                            covariates,
                            shared,
                            batch_size,
                            num_samples,
                            _daily(freq),
                            fast,
                        )
                        for shared in _passes(
                            cross_learning, len(panel.targets)
                        )
                    ],
                    axis=0,
                )
        ordered = values.reshape(len(future), -1)[np.argsort(panel.keys.index)]
        rows = np.repeat(np.arange(len(future)), len(levels))
        result = future[["unique_id", "ds"]].iloc[rows].reset_index(drop=True)
        result["quantile"] = np.tile(levels, len(future))
        result["prediction"] = ordered.ravel()
        return result

    return predict


def chronos_model(
    checkpoint: str | pathlib.Path = _chronos_source.DEFAULT,
    *,
    revision: str | None = None,
    device: str = "cpu",
    covariates: bool = False,
    cross_learning: bool | str = False,
    num_samples: int = 100,
    seed: int = 0,
    batch_size: int = 32,
    fast: bool = False,
) -> Forecaster:
    """Builds a median forecaster for run() with chronos_quantiles options."""
    median = chronos_quantiles(
        checkpoint,
        quantiles=(0.5,),
        revision=revision,
        device=device,
        covariates=covariates,
        cross_learning=cross_learning,
        num_samples=num_samples,
        seed=seed,
        batch_size=batch_size,
        fast=fast,
    )

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns the median, including for the sample-based T5 models."""
        points = median(history, future, freq=freq).drop(columns="quantile")
        return points.set_axis(future.index)

    return predict
