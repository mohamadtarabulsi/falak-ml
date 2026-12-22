# SPDX-License-Identifier: SUL-1.0
"""Neural encoders, a shared multi-lead decoder and window training."""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import nn

from falak_ml.forecast import _distributions
from falak_ml.forecast._neural_batches import WindowBatches
from falak_ml.forecast._neural_factory import make as _make
from falak_ml.forecast._neural_factory import device as _device
from falak_ml.forecast import _neural_embedding
from falak_ml.forecast import _neural_likelihood as likelihood
from falak_ml.forecast import _neural_dropout
from falak_ml.forecast import _neural_extensions
from falak_ml.forecast._neural_objective import inputs_for as _inputs
from falak_ml.forecast._neural_objective import loss_for as _loss
from falak_ml.forecast import _neural_collective
from falak_ml.forecast import _neural_devices
from falak_ml.forecast import _neural_resume
from falak_ml.forecast import _neural_steps
from falak_ml.forecast import _neural_weights as weighting
from falak_ml.forecast import _neural_laws as laws
from falak_ml.forecast import _neural_windows
from falak_ml.forecast import _regression_features as features

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural

_INIT_LOCK = threading.Lock()


def _initialize(
    recipe: _Neural,
    grid: features.Panel,
    initial: nn.Module | None,
    trainable: tuple[str, ...] | None,
) -> nn.Module:
    """Builds the seeded network, then copies and freezes earlier weights."""
    with _INIT_LOCK, torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(recipe.seed)
        network = _make(
            recipe,
            grid.known.shape[2],
            getattr(grid, "categories", ()),
            getattr(grid, "layout", (0, 0)),
        ).float()
    if initial is not None:
        network.load_state_dict(initial.state_dict())
    if trainable is not None:
        names = frozenset(trainable)
        for name, parameter in network.named_parameters():
            parameter.requires_grad_(name in names)
    network.layout = getattr(grid, "layout", (0, 0))
    return network


def _probe(session, valid, objective, probe, size: int) -> bool:
    """Trains with a probe. Returns False if it diverged or asked to stop."""
    anchor = None
    while session.running:
        session.begin()
        for group in _neural_steps.groups(session, valid):
            if not _neural_steps.step(session, group, objective, probe):
                probe.diverged = True
                return False
            if anchor is None:
                anchor = group[:size]
            # Score a fixed training minibatch with dropout disabled.
            with torch.inference_mode():
                session.network.eval()
                stop = probe.record(objective(anchor).item())
                session.network.train()
            if stop:
                return False
    return True


@_neural_devices.spread
def train(
    recipe: _Neural,
    grid: features.Panel,
    frame: pd.DataFrame,
    freq: str,
    *,
    checkpoint: str | os.PathLike[str] | None = None,
    resume: bool = False,
    initial: nn.Module | None = None,
    trainable: tuple[str, ...] | None = None,
    callbacks=(),
    training_options=None,
    best=None,
    probe=None,
    prepared: WindowBatches | None = None,
    validate=None,
) -> tuple[nn.Module, _neural_windows.Training] | None:
    """Trains on panel windows without materializing their full expansion."""
    _neural_windows.check_targets(recipe.likelihood, frame["y"].to_numpy())
    if recipe.output_chunk_shift and prepared is None:
        raise ValueError("Use fit or fit_from_dataset with output_chunk_shift")
    batches = prepared or WindowBatches.build(recipe, grid, frame)
    validation = batches.validation
    windows = batches.width
    device = _device(recipe.device)
    team = _neural_collective.active()
    if team is not None:
        team.check(recipe, device)
    network = _initialize(recipe, grid, initial, trainable)
    held_out = None if probe else weighting.validation(grid, validation)
    network.to(device)
    optimizer, scheduler, loss = _neural_extensions.configure(
        recipe, network, training_options, checkpoint, resume
    )
    generator = torch.Generator(device="cpu").manual_seed(recipe.seed)
    session = _neural_resume.Session(recipe, network, optimizer, generator)
    session.scheduler = scheduler
    session.start(frame, freq, checkpoint, resume, callbacks, initial)

    if team is not None:
        team.prepare(session, frame, freq, grid, batches, held_out, best)
        # All ranks restore and verify the same epoch before rank zero can
        # publish an incumbent or replace the recovery archive.
        if team.rank:
            session.callbacks = ()
            session.path = None
            best = None
    session.claim()
    if best is not None:
        best.attach(session)

    def objective(starts):
        indices = (starts // windows, starts % windows)
        with _neural_steps.arithmetic(recipe, device):
            losses = _loss(
                recipe.context,
                network,
                *batches.gather(
                    indices, recipe.context, recipe.output_chunk_shift
                ),
                loss,
            )
        return weighting.mean(losses, batches.weights, indices)

    if probe is not None and not _probe(
        session, batches.valid, objective, probe, recipe.batch_size
    ):
        return None
    while session.running:
        session.begin()
        for group in _neural_steps.groups(session, batches.valid):
            _neural_steps.step(session, group, objective, None)
        score = _score(recipe, network, grid, validation, held_out, validate)
        if team is not None:
            score = team.check_score(score)
        session.advance(score)
        if team is not None:
            team.check_stop(session)
        if scheduler is not None and session.running:
            _neural_extensions.advance(scheduler, score)
    result = session.finish(device)
    if team is not None:
        team.verify(session.network)
    return result


def _score(recipe, network, grid, validation, held_out, validate):
    """Returns the loss of this epoch, or None without validation."""
    if validation:
        return _evaluate(recipe, network.eval(), grid, validation, held_out)
    if validate is not None:
        return validate(network.eval(), _rollout)
    return None


@torch.inference_mode()
def _evaluate(
    recipe: _Neural,
    network: nn.Module,
    grid: features.Panel,
    validation: list[tuple[int, int]],
    weights: np.ndarray | None,
) -> float:
    """Uses only inputs released at each validation origin."""
    block = recipe.block_size
    total = 0.0
    series = len(grid.targets)
    batches = range(0, series, recipe.batch_size)
    team = _neural_collective.active()
    if team is not None:
        batches = team.share(batches)
    for stop, origin in validation:
        end = origin + block
        for start in batches:
            ids = slice(start, start + recipe.batch_size)
            known = grid.known[ids, :end]
            if recipe.output_chunk_shift:
                known = np.concatenate(
                    (known[:, :stop], known[:, origin:]), axis=1
                )
            predicted = _rollout(
                recipe,
                network,
                torch.from_numpy(grid.targets[ids, :stop]),
                torch.from_numpy(known),
                end - stop - recipe.output_chunk_shift,
            )
            actual = grid.targets[ids, origin:end]
            errors = np.abs(predicted[:, -block:] - actual)
            if weights is not None:
                offset = origin - validation[0][1]
                errors *= weights[ids, offset : offset + block]
            total += float(errors.sum())
    if team is not None:
        total = team.total(total)
    if weights is not None:
        return total
    return total / (series * len(validation) * block)


def _rollout(
    recipe: _Neural,
    network: nn.Module,
    targets: torch.Tensor,
    known: torch.Tensor,
    horizon: int,
    generator: torch.Generator | np.random.Generator | None = None,
    collected: list[torch.Tensor] | None = None,
) -> np.ndarray:
    """Feeds back the specific values drawn in each path across blocks."""
    if recipe.output_chunk_shift and horizon > recipe.block_size:
        raise ValueError("Shifted horizon must fit within block_size")
    original_units = recipe.likelihood in _neural_windows.ORIGINAL
    context = recipe.context
    if targets.shape[1] < context:
        raise ValueError(f"Prediction needs {context} periods per series")
    result = targets.new_empty((len(targets), context + horizon))
    result[:, :context] = targets[:, -context:]
    known = known[:, -result.shape[1] :]
    if network.layout[0]:
        # Later recursive blocks must never see withheld observations.
        known = known.clone()
        start_col = known.shape[2] - sum(network.layout)
        known[:, context:, start_col : start_col + network.layout[0]] = 0
    device = next(network.parameters()).device
    for start in range(0, horizon, recipe.roll):
        offset = start + context
        stop = offset + recipe.block_size
        past, future, center, scale = _inputs(
            result[:, start:offset],
            known[:, start:stop],
            original_units,
            network.layout,
            isinstance(network, (likelihood.DeepAR, likelihood.WaveNet)),
        )
        past, future = past.to(device), future.to(device)
        past, future = _neural_embedding.embed(network, past, future)
        if isinstance(network, likelihood.Likelihood):
            factor = scale.float() if device.type == "mps" else scale
            collector = [] if collected is not None else None
            value = network(
                past, future, factor.to(device), generator, collector
            )
            if collector:
                values = torch.cat(collector, dim=1).cpu()[:, : recipe.roll]
                collected.append(
                    laws.unscale(recipe.likelihood, values, center, scale)
                )
        else:
            value = network(past, future)
        value = value[:, : recipe.roll].cpu()
        result[:, offset : offset + recipe.roll] = (
            value if original_units else center + scale * value
        )
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite neural predictions. Rescale inputs.")
    return result[:, context:].numpy()


@torch.inference_mode()
def predict(
    recipe: _Neural,
    network: nn.Module,
    grid: features.Panel,
    *,
    parameters: bool = False,
) -> pd.DataFrame:
    """Extends the panel using conditional point forecasts."""
    _neural_windows.check_targets(recipe.likelihood, grid.targets)
    chunks = [] if parameters else None
    values = _rollout(
        recipe,
        network,
        torch.from_numpy(grid.targets),
        torch.from_numpy(grid.known),
        grid.horizon,
        collected=chunks,
    )
    frame = grid.keys.copy()
    frame["prediction"] = values.ravel()
    if chunks:
        laws.attach(frame, recipe.likelihood, chunks)
    return frame.sort_index()


@torch.inference_mode()
def simulate(
    recipe: _Neural,
    network: nn.Module,
    grid: features.Panel,
    count: int,
    seed: int,
) -> np.ndarray:
    """Simulates in bounded batches, preserving each series and path ID."""
    _neural_windows.check_targets(recipe.likelihood, grid.targets)
    if recipe.dropout:
        network = _neural_dropout.sample(network, seed)
        generator = None
    elif recipe.likelihood == "gaussian":
        generator = torch.Generator(device="cpu").manual_seed(seed)
    else:
        generator = np.random.default_rng(seed)
    targets = torch.from_numpy(grid.targets[:, -recipe.context :])
    known = torch.from_numpy(grid.known[:, -(recipe.context + grid.horizon) :])
    values = np.empty((len(targets) * count, grid.horizon))
    for start in range(0, len(values), 256):
        stop = min(start + 256, len(values))
        ids = torch.arange(start, stop, device="cpu") // count
        values[start:stop] = _rollout(
            recipe, network, targets[ids], known[ids], grid.horizon, generator
        )
    return (
        values.reshape((len(targets), count, grid.horizon))
        .swapaxes(1, 2)
        .reshape((-1, count))
    )


def restore(
    recipe: _Neural,
    n_known: int,
    arrays: np.lib.npyio.NpzFile,
    layout: tuple[int, int] = (0, 0),
    categories: tuple[tuple[str, int], ...] = (),
) -> nn.Module:
    """Checks weight names and shapes on a model without parameter storage."""
    with torch.device("meta"):
        network = _make(
            recipe,
            n_known + 7 * recipe.calendar + sum(layout),
            categories,
            layout,
        )
    network.layout = layout
    state = network.state_dict()
    if sorted(arrays.files) != sorted([*state, "metadata"]):
        raise ValueError("Unexpected parameters")
    weights = {}
    for name, param in state.items():
        values = arrays[name]
        if (
            values.dtype != np.float32
            or values.shape != tuple(param.shape)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid weights for {name}")
        weights[name] = torch.from_numpy(values)
    network.load_state_dict(weights, assign=True)
    return network.eval().requires_grad_(False)


@torch.inference_mode()
def quantiles(
    recipe: _Neural, network: nn.Module, grid: features.Panel
) -> pd.DataFrame:
    """Returns each conditional quantile with median feedback between steps."""
    chunks = []
    _rollout(
        recipe,
        network,
        torch.from_numpy(grid.targets),
        torch.from_numpy(grid.known),
        grid.horizon,
        collected=chunks,
    )
    values = torch.cat(chunks, dim=1).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite neural quantiles. Rescale inputs.")
    order = np.argsort(grid.keys.index)
    rows = _distributions.expand(
        grid.keys.iloc[order], "quantile", np.asarray(recipe.quantile_levels)
    )
    rows["prediction"] = values.reshape(len(grid.keys), -1)[order].ravel()
    return rows
