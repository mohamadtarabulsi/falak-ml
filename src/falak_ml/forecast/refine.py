# SPDX-License-Identifier: SUL-1.0
"""Fits forecasting checkpoints and reuses them at later panel origins."""

from collections import abc
import dataclasses
import functools
import importlib
import json
import pathlib
import shutil
import tempfile
from typing import Any

import pandas as pd

from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _checkpoint_validation
from falak_ml.forecast import _checkpoint_windows
from falak_ml.forecast import _refine_heads
from falak_ml.forecast import _refine_tirex
from falak_ml.forecast import _refine_training
from falak_ml.forecast import _regression_features
from falak_ml.forecast import panel
from falak_ml.forecast import patchtstfm
from falak_ml.forecast import t0
from falak_ml.forecast import timesfm
from falak_ml.forecast import timesfm3
from falak_ml.forecast import tirex
from falak_ml.forecast import toto
from falak_ml.forecast import toto1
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
_PREDICTORS = {
    "patchtstfm": (
        patchtstfm.patchtstfm_model,
        patchtstfm.patchtstfm_quantiles,
    ),
    "t0": (t0.t0_model, t0.t0_quantiles),
    "timesfm": (timesfm.timesfm_model, timesfm.timesfm_quantiles),
    "timesfm3": (timesfm3.timesfm3_model, timesfm3.timesfm3_quantiles),
    "tirex": (_refine_tirex.point, _refine_tirex.distribution),
    "tirex2": (tirex.tirex2_model, tirex.tirex2_quantiles),
    "toto": (toto.toto_model, toto.toto_quantiles),
    "toto1": (toto1.toto1_model, toto1.toto1_quantiles),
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


def _record(path: pathlib.Path) -> dict[str, Any]:
    """Requires a supported family and usable dates before loading a fit."""
    record = json.loads((path / "falak_fit.json").read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("family"), str)
        or record["family"] not in _SOURCES
        or not isinstance(record.get("freq"), str)
        or not isinstance(record.get("origin"), str)
        or not isinstance(record.get("history_end"), str)
    ):
        raise ValueError("Invalid fit metadata.")
    if not isinstance(record.get("joint", False), bool) or (
        record.get("joint")
        and (
            record["family"] not in ("toto", "toto1", "tirex2")
            or not isinstance(record.get("joint_series"), list)
            or not record["joint_series"]
            or not all(isinstance(key, str) for key in record["joint_series"])
        )
    ):
        raise ValueError("Invalid joint fit metadata.")
    known = record.get("known", [])
    if (
        not isinstance(known, list)
        or not all(isinstance(name, str) and name for name in known)
        or len(known) != len(set(known))
        or known
        and record["family"] not in ("toto", "tirex2")
    ):
        raise ValueError("Invalid known features in fit metadata.")
    origin = pd.Timestamp(record["origin"])
    end = pd.Timestamp(record["history_end"])
    if origin.tz is not None or end.tz is not None or not origin > end:
        raise ValueError("Invalid fit metadata.")
    return record


def _check_cutoff(
    record: dict[str, Any], history: pd.DataFrame, future: pd.DataFrame
) -> None:
    """Rejects earlier windows even if the same labels were available."""
    if (
        record.get("joint")
        and sorted(history.unique_id.unique().tolist())
        != record["joint_series"]
    ):
        raise ValueError("Expected the same series as the joint fit.")
    if record.get("known") and record["known"] != list(
        future.drop(columns=["unique_id", "ds"])
    ):
        raise ValueError("Expected the same known features in training order.")
    origin = future.attrs.get("forecast_origin", future.ds.min())
    if not origin >= pd.Timestamp(
        record["origin"]
    ) or not history.ds.max() >= pd.Timestamp(record["history_end"]):
        raise ValueError("Forecast window precedes the checkpoint fit cutoff.")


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
    validation_windows: int = 0,
    patience: int | None = None,
    min_delta: float = 0.0,
    batch_size: int = 8,
    context_length: int = 256,
    learning_rate: float = 1e-4,
    seed: int = 0,
    scope: str = "head",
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
        validation_windows: Reserve this many nonoverlapping forecast windows
            and export the weights with the lowest held-out loss.
        patience: Stop after this many updates without sufficient improvement.
        min_delta: Minimum loss reduction to reset patience.
        batch_size: Historical windows sampled per update.
        context_length: Upper bound on each training window's input length.
        learning_rate: Adam learning rate.
        seed: Seed for selecting series and start dates.
        scope: Update the output layers ("head") or the network including
            its backbone ("full"). The latter needs more memory.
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
    )
    if joint and family not in ("toto", "toto1", "tirex2"):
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
    pinned = _SOURCES[family]
    checkpoint, revision = _checkpoint_forecast.source(
        next(iter(pinned)) if checkpoint is None else checkpoint,
        revision,
        pinned,
    )
    plan = panel.prepare(data, freq=freq, known=known)
    if plan.known and family not in ("toto", "tirex2"):
        raise ValueError(
            "Only TiRex 2 and Toto 2 support known features in this trainer."
        )
    origin = plan.next_date if origin is None else origin
    history, future = plan.window(
        origin, horizon, max_history=max_history, include_releases=True
    )
    window = _regression_features.make_panel(history, future, plan.freq, False)
    eligible = _checkpoint_windows.eligible(
        history, future, known=bool(plan.known), joint=joint
    )
    previous = None
    source = checkpoint
    if isinstance(checkpoint, pathlib.Path):
        if (
            checkpoint.name == "weights"
            and (checkpoint.parent / "falak_fit.json").is_file()
        ):
            checkpoint = checkpoint.parent
        if (checkpoint / "falak_fit.json").is_file():
            previous = _record(checkpoint)
            if previous["family"] != family or previous["freq"] != plan.freq:
                raise ValueError("Different model family or panel frequency.")
            if previous.get("joint", False) != joint:
                raise ValueError("Continue with the previous joint setting.")
            _check_cutoff(previous, history, future)
            source = checkpoint / "weights"
    validation = _checkpoint_validation.reserve(
        policy, history, future, eligible, previous
    )
    _refine_heads.dependencies(family, remote=isinstance(source, str))
    full = scope == "full"
    if family == "tirex":
        folder = pathlib.Path(source)
        head = _refine_tirex.load(
            folder, device, sha256, resuming=previous is not None, full=full
        )
    else:
        folder = _checkpoint_forecast.directory(source, revision)
        head = _refine_heads.load(family, folder, device, full=full)
    losses, trainable = _refine_training.optimize(
        head, window, schedule, eligible, validation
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


def _trainer(family: str) -> abc.Callable[..., pathlib.Path]:
    """Shares the same public signature and documentation across families."""
    train = functools.partial(_finetune, family)
    train.__doc__ = _finetune.__doc__
    return train


finetune_patchtstfm = _trainer("patchtstfm")
finetune_t0 = _trainer("t0")
finetune_timesfm = _trainer("timesfm")
finetune_timesfm3 = _trainer("timesfm3")
finetune_tirex = _trainer("tirex")
finetune_tirex2 = _trainer("tirex2")
finetune_toto = _trainer("toto")
finetune_toto1 = _trainer("toto1")


def _predictor(
    path: str | pathlib.Path,
    device: str,
    options: dict[str, Any] | None,
) -> abc.Callable[..., pd.DataFrame]:
    """Restores a native forecaster and guards each reuse at its own origin."""
    path = pathlib.Path(path).resolve()
    metadata = _record(path)
    family = metadata["family"]
    if family != "toto1" and options is not None:
        options = {"quantiles": options["quantiles"]}
    factory = _PREDICTORS[family][int(options is not None)]
    if metadata.get("joint"):
        options = {**(options or {}), "joint": True}
    if family == "toto" and metadata.get("known"):
        options = {**(options or {}), "covariates": True}
    forecast = factory(path / "weights", device=device, **(options or {}))

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        if metadata["freq"] != freq:
            raise ValueError("Forecast frequency differs from the fit.")
        _check_cutoff(metadata, history, future)
        return forecast(history, future, freq=freq)

    return predict


def finetuned_model(
    path: str | pathlib.Path, *, device: str = "cpu"
) -> abc.Callable[..., pd.DataFrame]:
    """Restores a guarded point forecaster from a fitted provider directory."""
    return _predictor(path, device, None)


def finetuned_quantiles(
    path: str | pathlib.Path,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    device: str = "cpu",
    num_samples: int = 100,
    seed: int = 0,
) -> abc.Callable[..., pd.DataFrame]:
    """Restores quantiles. Only Toto 1 uses num_samples and seed."""
    if quantiles is None:
        raise ValueError("Specify at least one quantile.")
    options = dict(quantiles=quantiles, num_samples=num_samples, seed=seed)
    return _predictor(path, device, options)
