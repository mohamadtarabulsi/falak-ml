# SPDX-License-Identifier: SUL-1.0
"""Trains and simulates multivariate neural forecasts with PyTorch."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from falak_ml.forecast._joint_neural_linear import JointLinear
from falak_ml.forecast._neural_backend import _INIT_LOCK
from falak_ml.forecast import _joint_neural_elliptical as elliptical
from falak_ml.forecast import _joint_neural_simplex as simplex
from falak_ml.forecast import _neural_blocks as blocks
from falak_ml.forecast import _joint_neural_weights
from falak_ml.forecast import _neural_extensions
from falak_ml.forecast import _neural_factory
from falak_ml.forecast import _neural_recurrent
from falak_ml.forecast import _neural_resume
from falak_ml.forecast import _neural_scaling
from falak_ml.forecast import _neural_steps
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast._neural_objective import hold_level


def network(recipe, size, channels, layout=(0, 0)):
    """Uses one temporal encoder and one vector-valued decoder per lead."""
    covariance = size * (size + 1) // 2
    outputs = {
        None: 0,
        "dirichlet": 1,
        "gaussian": covariance,
        "student_t": covariance + 1,
    }[recipe.likelihood]
    if recipe.architecture in {"dlinear", "nlinear"}:
        return JointLinear(
            recipe, size, channels, layout, size + outputs
        ).float()
    width = recipe.hidden_size
    # Each target contributes a local deviation and a signed log level.
    covariates = 2 * size + channels - 1
    if recipe.linear_skip:
        model = _neural_recurrent.Recurrent(recipe, covariates, size)
    else:
        model = blocks.Network(recipe, covariates)
    model.student = recipe.likelihood == "student_t"
    model.simplex = recipe.likelihood == "dirichlet"
    model.layout = tuple(size * columns for columns in layout)
    model.head = nn.Sequential(
        nn.Linear(width + channels, width),
        nn.SiLU(),
        nn.Linear(width, size + outputs),
    )
    return model.float()


def _matrices(recipe, grid):
    """Flattens per-series inputs, retaining a single copy of the calendar."""
    if recipe.likelihood == "dirichlet":
        simplex.check(torch.from_numpy(grid.targets.T))
    size, steps, width = grid.known.shape
    observed, fixed = getattr(grid, "layout", (0, 0))
    names = width - (7 if recipe.calendar else 0) - observed - fixed
    known = grid.known[:, :, :names].transpose(1, 0, 2)
    known = known.reshape(steps, size * names)
    if recipe.calendar:
        known = np.concatenate(
            (known, grid.known[0, :, names : names + 7]), axis=1
        )
    offset = width - observed - fixed
    for columns in (observed, fixed):
        if columns:
            extra = grid.known[:, :, offset : offset + columns].transpose(
                1, 0, 2
            )
            known = np.concatenate(
                (known, extra.reshape(steps, size * columns)), axis=1
            )
            offset += columns
    return torch.from_numpy(grid.targets.T), torch.from_numpy(known), names


def _scaled(model, grid):
    """Applies one transform per column, shared by all targets."""
    known = _neural_scaling.apply(model, torch.from_numpy(grid.known))
    return dataclasses.replace(grid, known=known.numpy())


def _hide_past(model, known, count):
    """Hides past values and observation flags after the last release."""
    past, fixed = model.layout
    if not past:
        return known
    masked = known.clone()
    start = known.size(-1) - past - fixed
    masked[..., count:, start : start + past] = 0
    return masked


def _features(model, known, count):
    """Scales only calendar and scheduled channels within each context."""
    known = _hide_past(model, known, count)
    columns = known.size(2) - sum(model.layout)
    if not columns:
        return known
    prefix = known[:, :count, :columns]
    spread = prefix.std(dim=1, correction=0, keepdim=True)
    scaled = (
        known[:, :, :columns] - prefix.mean(1, keepdim=True)
    ) / spread.clamp(min=1)
    return torch.cat((scaled, known[:, :, columns:]), dim=2)


def _forward(model, past, known):
    """Normalizes every example strictly within the given context window."""
    _, count, size = past.shape
    center = past[:, -1:]
    scale = past.std(dim=1, correction=0, keepdim=True)
    scale = torch.where(scale > 0, scale, center.abs().clamp(min=1))
    levels = past.sign() * torch.log1p(past.abs())
    deviation = (past - center) / scale
    known = _features(model, known, count)
    inputs = torch.cat((deviation, levels, known[:, :count]), dim=2)
    device = next(model.parameters()).device
    raw = model(inputs.float().to(device), known[:, count:].float().to(device))
    if raw.device.type == "mps":
        # Triangular solves are not available on every accelerator.
        raw = raw.cpu()
    if model.simplex:
        return simplex.concentration(raw, center), None, 0, 1, None
    df = None
    if model.student:
        df = 2.1 + functional.softplus(raw[..., -1])
        raw = raw[..., :-1]
    factor = None
    if raw.shape[-1] > size:
        factor = elliptical.cholesky(raw[..., size:], size)
    return raw[..., :size], factor, center, scale, df


def _loss(recipe, model, targets, known, weights=None):
    """Scores all components jointly, omitting data-only normalizing terms."""
    count = recipe.context
    mean, factor, center, scale, df = _forward(model, targets[:, :count], known)
    if model.simplex:
        return simplex.loss(mean, targets[:, count:], weights)
    observed = ((targets[:, count:] - center) / scale).float().to(mean.device)
    if weights is not None:
        weights = weights.to(mean)
    if factor is None:
        objective = {
            "mse": functional.mse_loss,
            "mae": functional.l1_loss,
        }.get(recipe.loss, functional.smooth_l1_loss)
        if weights is not None:
            return (
                objective(mean, observed, reduction="none") * weights
            ).mean()
        return objective(mean, observed)
    errors = (observed - mean).unsqueeze(-1)
    standardized = torch.linalg.solve_triangular(factor, errors, upper=False)
    log_scale = factor.diagonal(dim1=-2, dim2=-1).log()
    if df is not None:
        return elliptical.student_loss(
            df, standardized.squeeze(-1), log_scale, weights
        )
    values = 0.5 * standardized.squeeze(-1).square() + log_scale
    if weights is not None:
        values = values * weights
    return values.mean()


@torch.inference_mode()
def _rollout(
    recipe, model, targets, known, count=1, generator=None, moments=None
):
    """Feeds each path's entire target vector back between direct blocks."""
    context = recipe.context
    past = targets[-context:].expand(count, -1, -1)
    known = known[None, len(targets) - context :]
    known = _neural_scaling.withhold(model, known, context)
    chunks = []
    for first in range(0, known.shape[1] - context, recipe.roll):
        local = known[:, first : first + context + recipe.block_size]
        mean, factor, center, scale, df = _forward(
            model, past, local.expand(count, -1, -1)
        )
        if model.simplex:
            if moments is not None:
                alpha = mean[0, : recipe.roll]
                moments.append((simplex.covariance(alpha), alpha.sum(-1)))
            mean = (
                mean / mean.sum(-1, keepdim=True)
                if generator is None
                else simplex.draw(mean, generator)
            )
        elif moments is not None:
            moments.append(elliptical.moments(factor, scale, df, recipe.roll))
        if generator is not None and factor is not None:
            innovations = torch.randn(
                (*mean.shape, 1),
                generator=generator,
                device="cpu",
                dtype=mean.dtype,
            )
            shocks = (factor.cpu() @ innovations).squeeze(-1)
            if df is not None:
                shocks = shocks * elliptical.radial(df, generator)[..., None]
            mean = mean.cpu() + shocks
        scale = hold_level(recipe, model.layout, past, local, scale)
        block = center + scale * mean.cpu().double()[:, : recipe.roll]
        if not torch.isfinite(block).all():
            raise ValueError(
                "Nonfinite joint neural forecast. Lower learning_rate."
            )
        chunks.append(block)
        past = torch.cat((past, block), dim=1)[:, -context:]
    return torch.cat(chunks, dim=1)


def _score(recipe, model, splits, targets, known, weights=None):
    """Predicts across every release gap before scoring the reserved leads."""
    model.eval()
    scores = []
    for stop, origin in splits:
        end = origin + recipe.block_size
        forecast = _rollout(recipe, model, targets[:stop], known[:end])
        errors = forecast[0, -recipe.block_size :] - targets[origin:end]
        if weights is not None:
            errors = errors * weights[origin:end]
        scores.append(errors.abs().mean().item())
    return float(np.mean(scores))


def _starts(recipe, history, stop, after):
    """Requires every output of an update block to be newly published."""
    count = stop - recipe.context - recipe.block_size + 1
    if count < 1:
        raise ValueError("Training needs context + block_size released dates")
    starts = recipe.training_starts(count)
    if after is None:
        return torch.from_numpy(starts)
    released = history.groupby("ds")["available_at"].min().gt(after)
    eligible = np.lib.stride_tricks.sliding_window_view(
        released.to_numpy()[recipe.context : stop], recipe.block_size
    )
    starts = starts[eligible.all(axis=1)[starts]]
    if starts.size == 0:
        raise ValueError(
            "new_only needs a complete newly released target block"
        )
    return torch.from_numpy(starts)


def train(
    recipe,
    grid,
    history,
    *,
    freq="",
    checkpoint=None,
    resume=False,
    callbacks=(),
    initial=None,
    after=None,
    sample_weight=None,
    time_limit=None,
):
    """Fits only on complete target blocks before the first validation gap."""
    targets, known, names = _matrices(recipe, grid)
    if targets.size(1) < 2:
        raise ValueError("Joint forecasting requires at least two targets")
    splits = windows.splits(
        history, recipe.validation_windows, recipe.block_size, bool(names)
    )
    stop = splits[0][0] if splits else len(targets)
    width = recipe.context + recipe.block_size
    eligible = _starts(recipe, history, stop, after)
    eligible, training, held_out = _joint_neural_weights.costs(
        recipe, history, splits, eligible, sample_weight
    )
    if training is not None:
        training = torch.from_numpy(training)
    if held_out is not None:
        held_out = torch.from_numpy(held_out)
    device = _neural_factory.device(recipe.device)
    with (
        _INIT_LOCK,
        torch.random.fork_rng(devices=[]),
        torch.device("cpu"),
    ):
        torch.random.default_generator.manual_seed(recipe.seed)
        model = network(
            recipe,
            targets.size(1),
            known.size(1),
            getattr(grid, "layout", (0, 0)),
        )
    rows = [values[:stop] for values in grid.known]
    _neural_scaling.prepare(model, recipe, grid, rows, initial)
    model.to(device)
    optimizer = (
        torch.optim.AdamW if recipe.optimizer == "adamw" else torch.optim.Adam
    )(
        model.parameters(),
        lr=recipe.learning_rate,
        weight_decay=recipe.weight_decay,
    )
    generator = torch.Generator(device="cpu").manual_seed(recipe.seed)
    parts = _neural_extensions.Components(optimizer)
    session = _neural_resume.Session(recipe, model, parts, generator)
    session.start(
        history,
        "joint:" + freq,
        checkpoint,
        resume,
        callbacks,
        initial,
        time_limit,
    )
    session.claim()
    known = _matrices(recipe, _scaled(model, grid))[1]
    offsets = torch.arange(width, device="cpu")

    def objective(starts):
        indices = starts[:, None] + offsets
        weights = (
            None if training is None else training[indices[:, recipe.context :]]
        )
        return _loss(recipe, model, targets[indices], known[indices], weights)

    while session.running and _neural_steps.epoch(session, eligible, objective):
        with session.average.applied():
            score = (
                _score(recipe, model, splits, targets, known, held_out)
                if splits
                else None
            )
        session.advance(score)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise session.diverged()
    return session.finish(device)


def predict(recipe, model, grid):
    """Returns direct locations, recursively extending beyond one block."""
    targets, known, _ = _matrices(recipe, _scaled(model, grid))
    values = _rollout(recipe, model, targets, known)[0].T
    frame = grid.keys.assign(prediction=values.numpy().ravel())
    return frame.sort_index().reset_index(drop=True)


def parameters(recipe, model, grid):
    """Labels per-lead marginal and cross-target moments in original units."""
    targets, known, _ = _matrices(recipe, _scaled(model, grid))
    moments = []
    locations = _rollout(recipe, model, targets, known, moments=moments)
    covariance = torch.cat([pair[0] for pair in moments]).numpy()
    stddev = np.sqrt(covariance.diagonal(axis1=1, axis2=2))
    correlation = covariance / stddev[:, :, None] / stddev[:, None, :]
    keys = grid.keys
    ids = keys["unique_id"].unique()
    rows = keys.iloc[np.repeat(np.arange(len(keys)), len(ids))].copy()
    rows["other_id"] = np.tile(ids, len(keys))
    rows["loc"] = np.repeat(locations[0].T.numpy().ravel(), len(ids))
    rows["stddev"] = np.repeat(stddev.T.ravel(), len(ids))
    rows["covariance"] = covariance.transpose(1, 0, 2).ravel()
    rows["correlation"] = correlation.transpose(1, 0, 2).ravel()
    if model.student or model.simplex:
        shape = torch.cat([pair[1] for pair in moments]).numpy()
        name = "df" if model.student else "concentration"
        rows[name] = np.tile(np.repeat(shape, len(ids)), len(ids))
    return rows.reset_index(drop=True)


def simulate(recipe, model, grid, count, seed):
    """Draws bounded batches of vector trajectories keyed by sample number."""
    targets, known, _ = _matrices(recipe, _scaled(model, grid))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draws = np.empty((len(grid.keys), count))
    for start in range(0, count, recipe.batch_size):
        size = min(count - start, recipe.batch_size)
        values = _rollout(recipe, model, targets, known, size, generator)
        draws[:, start : start + size] = values.numpy().T.reshape(-1, size)
    return draws
