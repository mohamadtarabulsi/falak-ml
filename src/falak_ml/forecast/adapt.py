# SPDX-License-Identifier: SUL-1.0
"""Adapts a fresh Chronos checkpoint to released panel history."""

from collections import abc
import dataclasses
import json
import math
import numbers
import pathlib
import tempfile

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _adapt_targets
from falak_ml.forecast import _checkpoint_data
from falak_ml.forecast import _checkpoint_validation
from falak_ml.forecast import _checkpoint_windows
from falak_ml.forecast import _chronos_source
from falak_ml.forecast import _pretrained_inputs
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _validation
from falak_ml.forecast import chronos
from falak_ml.forecast.chronos import _check_fit_cutoff
from falak_ml.forecast.data import DataSource


@dataclasses.dataclass(frozen=True)
class _Settings:
    """The initial weights and optimization schedule for one fresh fit."""

    checkpoint: str | pathlib.Path
    revision: str | None
    steps: int
    batch_size: int
    learning_rate: float
    seed: int
    device: str
    covariates: bool
    cross_learning: bool
    lora_rank: int | None
    policy: _checkpoint_validation.Policy


def _settings(
    checkpoint: str | pathlib.Path,
    revision: str | None,
    steps: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: str,
    covariates: bool,
    cross_learning: bool,
    lora_rank: int | None,
    policy: _checkpoint_validation.Policy,
) -> _Settings:
    """Checks the configuration before resolving any weights."""
    revision = _chronos_source.resolve(checkpoint, revision)
    if isinstance(checkpoint, pathlib.Path):
        checkpoint = checkpoint.resolve()
    elif (covariates is True or cross_learning is True) and not (
        "/chronos-2" in checkpoint or "/chronos-3" in checkpoint
    ):
        raise ValueError(
            "Using covariates or cross-learning requires "
            "Chronos-2 or Chronos-3."
        )
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, numbers.Real)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Expected a positive finite learning_rate.")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Expected a nonnegative integer seed below 2**32.")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("Expected device 'cpu' or 'cuda'.")
    if not isinstance(covariates, bool):
        raise ValueError("covariates must be boolean.")
    if not isinstance(cross_learning, bool):
        raise ValueError("cross_learning must be boolean.")
    if lora_rank is not None:
        lora_rank = _validation.positive(lora_rank, "lora_rank")
    return _Settings(
        checkpoint,
        revision,
        _validation.positive(steps, "steps"),
        _validation.positive(batch_size, "batch_size"),
        float(learning_rate),
        seed,
        device,
        covariates,
        cross_learning,
        lora_rank,
        policy,
    )


def _train(
    window: _regression_features.Panel,
    settings: _Settings,
    folder: pathlib.Path,
    usable: np.ndarray,
    selection: _checkpoint_validation.Selection | None,
    freq: str,
) -> tuple[pathlib.Path, list[float]]:
    """Fits weights in a private staging area, without optimizer saves.

    Returns:
        The folder of the weights and the training loss of every step.
    """
    inputs = _adapt_targets.examples(window, settings)
    ids = sorted(window.keys["unique_id"].unique())
    group = _adapt_targets.training_group(
        usable, selection, window.horizon, ids
    )
    provider, torch = _chronos_source.dependencies()
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select device='cpu'.")
    with _adapt_targets.seeded(torch, settings.seed):
        family, base = _chronos_source.load(
            provider, settings.checkpoint, settings.revision, settings.device
        )
        if (settings.covariates or settings.cross_learning) and family not in (
            "Chronos2Pipeline",
            "Chronos3Pipeline",
        ):
            raise ValueError(
                "Using covariates or cross-learning requires "
                "Chronos-2 or Chronos-3."
            )
        if window.horizon > base.model_prediction_length:
            raise ValueError(
                "Horizon including the reporting delay exceeds the checkpoint "
                f"prediction length of {base.model_prediction_length}. Tune "
                "with a shorter horizon. chronos_model can then forecast "
                "further with the tuned weights."
            )
        # The provider samples its own origins. Use a restricted sampler
        # and the same network loss if some origins are inadmissible.
        every = _adapt_targets.training_cuts(
            window.targets, window.horizon, None, settings.cross_learning
        )
        if (
            family == "Chronos2Pipeline"
            and not settings.cross_learning
            and np.array_equal(usable, every)
            and selection is None
            and settings.lora_rank is None
        ):
            fitted, losses = _adapt_targets.provider_fit(
                base,
                _adapt_targets.provider_inputs(inputs, group.rows),
                window.horizon,
                settings,
                folder,
            )
        else:
            fitted, losses = _adapt_targets.fit(
                torch,
                base,
                family,
                inputs,
                window.horizon,
                settings,
                folder,
                usable,
                group,
                selection,
                freq,
            )
        if not all(
            torch.isfinite(parameter).all().item()
            for parameter in fitted.model.parameters()
        ):
            raise ValueError("Training produced non-finite weights.")
    staged = folder / "finetuned-ckpt"
    _chronos_source.inspect_checkpoint(staged)
    return staged, losses


def _save(
    history: pd.DataFrame,
    future: pd.DataFrame,
    freq: str,
    settings: _Settings,
    output: pathlib.Path,
) -> pathlib.Path:
    """Publishes only a validated model and a record of the training cutoff."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new checkpoint directory: {output}")
    window = _checkpoint_data.align(history, future, freq)
    previous = _check_fit_cutoff(settings.checkpoint, history, future)
    origin = future.attrs.get("forecast_origin", future["ds"].min())
    eligible = _checkpoint_windows.eligible(
        history,
        future,
        known=settings.covariates and bool(window.known.shape[-1]),
        joint=settings.cross_learning,
    )
    usable = _adapt_targets.training_cuts(
        window.targets, window.horizon, eligible, settings.cross_learning
    )
    selection = _checkpoint_validation.reserve(
        settings.policy, history, future, eligible, previous, lengths=usable
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        staged, losses = _train(
            window,
            settings,
            pathlib.Path(folder),
            usable,
            selection,
            freq,
        )
        manifest = dict(
            dataclasses.asdict(settings),
            checkpoint=str(settings.checkpoint),
            freq=freq,
            origin=origin.isoformat(),
            history_start=history["ds"].min().isoformat(),
            history_end=history["ds"].max().isoformat(),
            periods=window.targets.shape[1],
            series=window.targets.shape[0],
            prediction_length=window.horizon,
            losses=losses,
            known=(
                list(future.drop(columns=["unique_id", "ds"]))
                if settings.covariates
                else []
            ),
        )
        policy = manifest.pop("policy")
        if selection is not None:
            manifest["validation"] = {**policy, **selection.record()}
        (staged / "falak_fit.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(output)
    return output


def finetune_chronos(
    data: DataSource,
    output: str | pathlib.Path,
    *,
    horizon: int,
    origin: pd.Timestamp | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    checkpoint: str | pathlib.Path = _chronos_source.DEFAULT,
    revision: str | None = None,
    steps: int = 10,
    batch_size: int = 8,
    learning_rate: float = 1e-6,
    seed: int = 0,
    device: str = "cpu",
    lora_rank: int | None = None,
    cross_learning: bool = False,
    validation_windows: int = 0,
    patience: int | None = None,
    min_delta: float = 0.0,
    max_history: int | None = None,
) -> pathlib.Path:
    """Fine-tunes Chronos at one origin and saves a reusable checkpoint.

    Args:
        data: Panel or CSV path, including release metadata. Series may
            start on different dates and miss targets.
        output: New directory for the checkpoint and training manifest.
        horizon: Number of scored periods starting at origin.
        origin: First scored timestamp. Defaults to the next panel date.
        freq: Pandas calendar frequency.
        known: Chronos-2 or Chronos-3 features known strictly before origin.
        checkpoint: Chronos-2, Chronos-3, Bolt or T5 ID or trusted local path.
        revision: Optional full Hub commit overriding the pinned revision.
        steps: Number of optimizer updates.
        batch_size: Provider batch size, including covariates.
        learning_rate: Initial learning rate for AdamW.
        seed: Integer in [0, 2**32).
        device: Either "cpu" or "cuda".
        lora_rank: Train rank-r query and value updates. None fits all weights.
        cross_learning: Share context across series at each sampled origin.
            Chronos-2 or 3 only. Allow a full panel in each batch.
        validation_windows: Reserve this many disjoint horizons for selection.
        patience: Stop after this many updates without sufficient improvement.
        min_delta: Loss reduction needed to reset patience.
        max_history: Maximum released periods per series.

    Returns:
        Path for chronos_model or chronos_quantiles at this or later origins.
    """
    plan = _checkpoint_data.prepare(
        data, freq=freq, known=known, joint=cross_learning
    )
    settings = _settings(
        checkpoint,
        revision,
        steps,
        batch_size,
        learning_rate,
        seed,
        device,
        bool(plan.known),
        cross_learning,
        lora_rank,
        _checkpoint_validation.settings(
            validation_windows, patience, min_delta
        ),
    )
    origin = plan.next_date if origin is None else origin
    history, future = plan.window(
        origin, horizon, max_history=max_history, include_releases=True
    )
    return _save(history, future, plan.freq, settings, pathlib.Path(output))


def finetuned_chronos_model(
    checkpoint: str | pathlib.Path = _chronos_source.DEFAULT,
    *,
    revision: str | None = None,
    steps: int = 10,
    batch_size: int = 8,
    learning_rate: float = 1e-6,
    seed: int = 0,
    device: str = "cpu",
    lora_rank: int | None = None,
    cross_learning: bool = False,
    validation_windows: int = 0,
    patience: int | None = None,
    min_delta: float = 0.0,
    covariates: bool = False,
) -> Forecaster:
    """Builds a median forecaster that fine-tunes Chronos every window.

    Args:
        checkpoint: Chronos-2, Chronos-3, Bolt or T5 ID or trusted local path.
        revision: Optional full Hub commit overriding the pinned revision.
        steps: Number of optimizer updates per origin.
        batch_size: Provider batch size, including covariates.
        learning_rate: Initial learning rate for AdamW.
        seed: Integer in [0, 2**32), reset at each origin.
        device: Either "cpu" or "cuda".
        lora_rank: Train rank-r query and value updates. None fits all weights.
        cross_learning: Share context across series at each sampled origin.
            Chronos-2 or 3 only. Allow a full panel in each batch.
        validation_windows: Reserve this many disjoint horizons for selection.
        patience: Stop after this many updates without sufficient improvement.
        min_delta: Loss reduction needed to reset patience.
        covariates: Include numeric features for Chronos-2 or Chronos-3.

    Returns:
        Callable for run. Each call discards its temporary checkpoint.
        For direct calls use Panel.window(..., include_releases=True)
        to check publication times at each sampled origin.
    """
    settings = _settings(
        checkpoint,
        revision,
        steps,
        batch_size,
        learning_rate,
        seed,
        device,
        covariates,
        cross_learning,
        lora_rank,
        _checkpoint_validation.settings(
            validation_windows, patience, min_delta
        ),
    )

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        history = _pretrained_inputs.without_past(history)
        with tempfile.TemporaryDirectory() as folder:
            path = _save(
                history, future, freq, settings, pathlib.Path(folder) / "fit"
            )
            return chronos.chronos_model(
                path,
                seed=seed,
                device=device,
                batch_size=settings.batch_size,
                covariates=covariates,
                cross_learning=cross_learning,
            )(history, future, freq=freq)

    return forecast
