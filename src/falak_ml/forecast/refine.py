# SPDX-License-Identifier: SUL-1.0
"""Fits forecasting checkpoints and reuses them at later panel origins."""

from collections import abc
import dataclasses
import functools
import importlib
import json
import os
import pathlib
import shutil
import tempfile
from typing import Any

import pandas as pd

from falak_ml.forecast import _checkpoint_data
from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _checkpoint_validation
from falak_ml.forecast import _checkpoint_windows
from falak_ml.forecast import _chronos_source
from falak_ml.forecast import _refine_fits
from falak_ml.forecast import _refine_heads
from falak_ml.forecast import _refine_records
from falak_ml.forecast import _refine_tirex
from falak_ml.forecast import _refine_training
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.patchtstfm import REVISIONS as _PATCH
from falak_ml.forecast.t0 import REVISIONS as _T0
from falak_ml.forecast.timesfm import _COMMIT, _MODEL
from falak_ml.forecast.tirex import _SECOND
from falak_ml.forecast.toto import REVISIONS as _TOTO2
from falak_ml.forecast.toto1 import REVISIONS as _TOTO

_SOURCES = {
    "patchtstfm": _PATCH,
    "t0": _T0,
    "timesfm": {_MODEL: _COMMIT},
    "timesfm3": {},
    "tirex": {},
    "tirex2": {_SECOND: "352636173653592b6dceb3fbeee9224ca97952a9"},
    "toto": _TOTO2,
    "toto1": _TOTO,
}


def _write(
    destination: pathlib.Path,
    source: pathlib.Path,
    head: _refine_heads.Head,
    metadata: dict[str, Any],
) -> None:
    """Exports the complete state without a serialized Python object."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staged = pathlib.Path(folder) / "staged"
        weights = staged / "weights"
        weights.mkdir(parents=True)
        if head.export is not None:
            head.export(weights)
        else:
            tensors = importlib.import_module("safetensors.torch")
            shutil.copyfile(source / "config.json", weights / "config.json")
            tensors.save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in head.weights.items()
                },
                weights / "model.safetensors",
            )
        (staged / "falak_fit.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staged.rename(destination)


def _check_family(family: str, checkpoint: str | pathlib.Path | None) -> None:
    """Names the right function for a published model of another family."""
    if not isinstance(checkpoint, str) or checkpoint in _SOURCES[family]:
        return
    published = {**_SOURCES, "chronos": _chronos_source.REVISIONS}
    for name, models in published.items():
        if checkpoint in models:
            raise ValueError(f"Train {checkpoint} with finetune_{name}.")


def _check_options(family, joint, sha256, checkpoint, acknowledge_license):
    """Checks the options that only some model families accept."""
    _check_family(family, checkpoint)
    if joint and family not in _refine_records.JOINT:
        raise ValueError(
            "Only Toto 1, Toto 2 and TiRex 2 support joint training."
        )
    if family != "tirex" and sha256 is not None:
        raise ValueError("Only original TiRex accepts sha256.")
    if family in ("timesfm3", "tirex"):
        name = "TiRex" if family == "tirex" else "TimesFM 3"
        if not isinstance(checkpoint, pathlib.Path):
            raise ValueError(f"{name} requires a local checkpoint Path.")
        if acknowledge_license is not True:
            raise ValueError(f"{name} requires acknowledge_license=True.")


def _continued(checkpoint):
    """Returns the checkpoint, its weights and the record of a prior fit."""
    if not isinstance(checkpoint, pathlib.Path):
        return checkpoint, checkpoint, None
    source = checkpoint
    if (
        checkpoint.name == "weights"
        and (checkpoint.parent / "falak_fit.json").is_file()
    ):
        checkpoint = checkpoint.parent
    if not (checkpoint / "falak_fit.json").is_file():
        return checkpoint, source, None
    record = _refine_records.read(checkpoint, _SOURCES)
    return checkpoint, checkpoint / "weights", record


def _load(family, source, revision, sha256, schedule, resuming):
    """Returns the weight folder and a head that trains the chosen scope."""
    _refine_heads.dependencies(family, remote=isinstance(source, str))
    full = schedule.scope != "head"
    if family == "tirex":
        folder = pathlib.Path(source)
        head = _refine_tirex.load(
            folder, schedule.device, sha256, resuming=resuming, full=full
        )
    else:
        folder = _checkpoint_forecast.directory(source, revision)
        head = _refine_heads.load(family, folder, schedule.device, full=full)
    if isinstance(schedule.scope, dict):
        _refine_heads.restrict(head, schedule.scope)
    return folder, head


def _finetune(
    family: str,
    data: DataSource,
    output: pathlib.Path | str,
    *,
    horizon: int,
    origin: pd.Timestamp | None = None,
    freq: str = "D",
    checkpoint: str | pathlib.Path | None = None,
    revision: str | None = None,
    sha256: str | None = None,
    acknowledge_license: bool = False,
    steps: int = 10,
    time_limit: float | None = None,
    validation_windows: int = 0,
    patience: int | None = None,
    min_delta: float = 0.0,
    batch_size: int = 8,
    context_length: int = 256,
    learning_rate: float = 1e-4,
    seed: int = 0,
    scope: str | dict[str, list[str]] = "head",
    lora_rank: int | None = None,
    joint: bool = False,
    known: abc.Sequence[str] = (),
    device: str = "cpu",
    max_history: int | None = None,
) -> pathlib.Path:
    """Fits a checkpoint on target history available at one origin.

    Args:
        data: Regular panel or CSV path with unique_id, ds, y and optional
            available_at timestamps.
        output: New directory for the guard metadata and full model weights.
        horizon: Number of scored periods. Training includes any release gap.
        origin: First scored date, defaulting to the next panel date.
        freq: Pandas frequency of the panel.
        checkpoint: Official ID, local provider directory or prior fit.
        revision: Full commit hash when overriding the default provider pin.
        sha256: Trusted hash of the original local TiRex checkpoint.
        acknowledge_license: Required for TiRex and TimesFM 3 fits.
        steps: Maximum number of Adam updates.
        time_limit: Seconds after which training stops. The first update
            always runs. Loading and saving weights takes extra time.
        validation_windows: Reserve this many nonoverlapping forecast windows
            and export the weights with the lowest held-out loss.
        patience: Stop after this many updates without sufficient improvement.
        min_delta: Minimum loss reduction to reset patience.
        batch_size: Historical windows sampled per update.
        context_length: Upper bound on each training window's input length.
        learning_rate: Adam learning rate, 1e-4 by default and 1e-5 for T0.
        seed: Seed for selecting series and start dates.
        scope: Update the output layers ("head") or the network including
            its backbone ("full"). The latter needs more memory. Name
            patterns such as {"unfreeze": ["decoder.*"]} or
            {"freeze": ["*.bias"]} choose from the whole network.
        lora_rank: Fit low-rank updates to eligible matrices in this scope.
        joint: Train Toto 1, Toto 2 or TiRex 2 on aligned panels so each
            series can attend to the others. Requires the same series on reuse.
        known: TiRex 2 or Toto 2 covariates at every step. Publication times in
            known_at must strictly precede the sampled historical origins.
        device: Either cpu or cuda.
        max_history: Cap on released periods before training.

    Returns:
        Directory for finetuned_model or finetuned_quantiles.
    """
    destination = pathlib.Path(output)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    policy = _checkpoint_validation.settings(
        validation_windows, patience, min_delta
    )
    schedule = _refine_training.Schedule(
        steps,
        batch_size,
        context_length,
        learning_rate,
        seed,
        device,
        scope,
        joint,
        lora_rank,
        time_limit,
    )
    _check_options(family, joint, sha256, checkpoint, acknowledge_license)
    pinned = _SOURCES[family]
    checkpoint, revision = _checkpoint_forecast.source(
        next(iter(pinned)) if checkpoint is None else checkpoint,
        revision,
        pinned,
    )
    plan = _checkpoint_data.prepare(data, freq=freq, known=known, joint=joint)
    if plan.known and family not in ("toto", "tirex2"):
        raise ValueError(
            "Only TiRex 2 and Toto 2 support known features in this trainer."
        )
    origin = plan.next_date if origin is None else origin
    history, future = plan.window(
        origin, horizon, max_history=max_history, include_releases=True
    )
    window = _checkpoint_data.align(history, future, plan.freq)
    eligible = _checkpoint_windows.eligible(
        history, future, known=bool(plan.known), joint=joint
    )
    lengths = _checkpoint_windows.contexts(
        window.targets, window.horizon, eligible, joint
    )
    checkpoint, source, previous = _continued(checkpoint)
    if previous is not None:
        _refine_records.check_continuation(previous, family, plan.freq, joint)
        _refine_records.check_cutoff(previous, history, future)
    reserve = functools.partial(
        _checkpoint_validation.reserve,
        *(policy, history, future, eligible, previous),
        lengths=lengths,
    )
    reserve()  # Refuses impossible settings before loading any weights.
    folder, head = _load(
        family, source, revision, sha256, schedule, previous is not None
    )
    validation = reserve(minimum=head.minimum)
    losses, trainable = _refine_training.optimize(
        head, window, schedule, lengths, validation
    )
    cutoff = future.attrs.get("forecast_origin", future.ds.min())
    metadata = dict(
        dataclasses.asdict(schedule),
        **dataclasses.asdict(policy),
        steps=int(steps),
        batch_size=int(batch_size),
        context_length=int(context_length),
        learning_rate=float(learning_rate),
        checkpoint=str(checkpoint),
        revision=revision,
        family=family,
        freq=plan.freq,
        origin=cutoff.isoformat(),
        history_start=history.ds.min().isoformat(),
        history_end=history.ds.max().isoformat(),
        periods=window.targets.shape[1],
        series=window.targets.shape[0],
        prediction_length=window.horizon,
        losses=losses,
        trainable_parameters=trainable,
        known=list(plan.known),
    )
    if validation is not None:
        metadata["validation"] = validation.record()
    if joint:
        metadata["joint_series"] = sorted(history.unique_id.unique().tolist())
    _write(destination, folder, head, metadata)
    return destination


def _trainer(family: str, **defaults) -> abc.Callable[..., pathlib.Path]:
    """Shares the same public signature and documentation across families."""
    train = functools.partial(_finetune, family, **defaults)
    train.__doc__ = _finetune.__doc__
    return train


finetune_patchtstfm = _trainer("patchtstfm")
# At the usual rate, T0 often forecasts worse after a fit than before.
finetune_t0 = _trainer("t0", learning_rate=1e-5)
finetune_timesfm = _trainer("timesfm")
finetune_timesfm3 = _trainer("timesfm3")
finetune_tirex = _trainer("tirex")
finetune_tirex2 = _trainer("tirex2")
finetune_toto = _trainer("toto")
finetune_toto1 = _trainer("toto1")


def finetuned_model(
    path: str | os.PathLike[str], *, device: str = "cpu"
) -> Forecaster:
    """Opens the output of any finetune function as a point forecaster."""
    return _refine_fits.load(path, device, None)


def finetuned_quantiles(
    path: str | os.PathLike[str],
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    device: str = "cpu",
    num_samples: int = 100,
    seed: int = 0,
) -> Forecaster:
    """Opens any fit for quantiles.

    Only Toto 1 and Chronos-T5 use num_samples and seed.
    """
    if quantiles is None:
        raise ValueError("Specify at least one quantile.")
    options = dict(quantiles=quantiles, num_samples=num_samples, seed=seed)
    return _refine_fits.load(path, device, options)
