# SPDX-License-Identifier: SUL-1.0
"""Weight updates for T5, Bolt and grouped Chronos networks."""

from collections import abc
import contextlib
import importlib
import math
import pathlib
import random
from typing import Any

import numpy as np

from falak_ml.forecast import _checkpoint_validation
from falak_ml.forecast import _checkpoint_windows
from falak_ml.forecast import _chronos_lora
from falak_ml.forecast import _chronos_scores
from falak_ml.forecast import _regression_features
from falak_ml.forecast.chronos import _as_float32, _RNG_LOCK


@contextlib.contextmanager
def seeded(torch: Any, seed: int) -> abc.Iterator[None]:
    """Restores the random streams changed by the provider and trainer."""
    devices = list(range(torch.cuda.device_count()))
    with _RNG_LOCK, torch.random.fork_rng(devices=devices):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def training_cuts(
    targets: np.ndarray, horizon: int, eligible: np.ndarray | None, joint: bool
) -> np.ndarray:
    """Marks cuts with a forecast length of history and an observed label.

    The networks mask missing targets, so a window may contain gaps. A
    joint window needs one series that qualifies.
    """
    seen = np.isfinite(targets)
    totals = np.pad(seen.cumsum(axis=1), ((0, 0), (1, 0)))
    usable = totals[:, horizon:] > totals[:, :-horizon]
    first = seen.argmax(axis=1)[:, None]
    usable &= np.arange(usable.shape[1]) >= first + horizon
    if joint:
        usable = usable.any(axis=0, keepdims=True)
    return usable if eligible is None else usable & eligible


def training_group(
    usable: np.ndarray,
    selection: _checkpoint_validation.Selection | None,
    horizon: int,
    ids: list[str],
) -> _checkpoint_windows.Group:
    """Reserves disjoint labels and rejects panels with no legal examples."""
    reason = f"less than {2 * horizon} periods of usable history"
    if selection is not None:
        reason += " before the held-out dates"
        if selection.cuts[0] < 2 * horizon:
            raise ValueError("Too little history before validation.")
        usable = usable[:, : selection.cuts[0] - horizon + 1]
    rows = np.flatnonzero(usable.any(axis=1))
    if len(rows) == 0:
        raise ValueError(
            "No eligible training windows with a full forecast length "
            "of context. Check available_at and known_at."
        )
    if len(usable) > 1:
        _checkpoint_windows.report_unused(ids, rows, reason)
    return _checkpoint_windows.Group(horizon, rows, usable[rows])


def provider_inputs(
    inputs: list[dict[str, Any]], rows: np.ndarray
) -> list[dict[str, Any]]:
    """Starts each training series at its first observed target."""
    result = []
    for row in rows:
        example = dict(inputs[row])
        first = int(np.isfinite(example["target"]).argmax())
        example["target"] = example["target"][first:]
        if "past_covariates" in example:
            past = example["past_covariates"]
            example["past_covariates"] = {k: v[first:] for k, v in past.items()}
        result.append(example)
    return result


def examples(
    window: _regression_features.Panel, settings: Any
) -> list[dict[str, Any]]:
    """Uses only history. Samples internal forecast origins."""
    periods = window.targets.shape[1]
    if periods < 2 * window.horizon:
        raise ValueError(
            "Need at least twice the forecast length in released history, "
            "including the reporting delay in the forecast length."
        )
    rows: list[dict[str, Any]] = [
        {"target": row} for row in _as_float32(window.targets)
    ]
    if settings.covariates:
        if not window.known.shape[-1]:
            raise ValueError("Expected known covariates in both panels.")
        features = _as_float32(window.known[:, :periods])
        for row, matrix in zip(rows, features, strict=True):
            past = {str(i): col.copy() for i, col in enumerate(matrix.T)}
            # None marks a feature as known at the provider's internal
            # origins. No values beyond released history enter the fit.
            row.update(
                past_covariates=past,
                future_covariates=dict.fromkeys(past),
            )
    if settings.cross_learning:
        if len(rows) < 2:
            raise ValueError("Cross-learning needs at least two series.")
        required = len(rows) * (1 + len(rows[0].get("past_covariates", {})))
        if settings.batch_size < required:
            raise ValueError(
                f"Cross-learning needs batch_size >= {required} to keep "
                "all series and their covariates in one group."
            )
    return rows


def _batch(
    torch: Any,
    rng: np.random.Generator,
    inputs: list[dict[str, Any]],
    context_length: int,
    horizon: int,
    size: int,
    cross_learning: bool,
    group: _checkpoint_windows.Group,
) -> tuple[Any, Any, int]:
    """Packs complete windows, keeping targets next to their known features."""
    channels = 1 + len(inputs[0].get("past_covariates", {}))
    # Keep at least one whole group, even if it exceeds the row budget.
    size = max(1, size // channels)
    if cross_learning:
        # Use one cut per complete panel. If series had different cuts,
        # one series' context could include another series' label dates.
        panels = size // len(inputs)
        rows = np.tile(np.arange(len(inputs)), panels)
        _, starts = group.draw(rng, panels, True)
        starts = np.repeat(starts, len(inputs))
    else:
        rows, starts = group.draw(rng, size, False)
    cuts = starts + horizon
    return _pack(torch, inputs, context_length, horizon, rows, cuts, channels)


def _pack(
    torch: Any,
    inputs: list[dict[str, Any]],
    context_length: int,
    horizon: int,
    rows: np.ndarray,
    cuts: np.ndarray,
    channels: int,
) -> tuple[Any, Any, int]:
    """Materializes only context and future values for the specified cuts."""
    size = len(rows)
    width = min(context_length, int(cuts.max()))
    history = np.full((size * channels, width), np.nan, dtype=np.float32)
    labels = np.empty((size * channels, horizon), dtype=np.float32)
    for i, (row, cut) in enumerate(zip(rows, cuts, strict=True)):
        example = inputs[row]
        features = example.get("past_covariates", {}).values()
        for j, series in enumerate((example["target"], *features)):
            index = i * channels + j
            context = series[max(0, cut - width) : cut]
            history[index, -len(context) :] = context
            labels[index] = series[cut : cut + horizon]
        if np.isnan(history[i * channels]).all():
            # A shared window may precede a series. Without a scale from its
            # own history, that series must not contribute to the loss.
            labels[i * channels] = np.nan
    return torch.from_numpy(history), torch.from_numpy(labels), channels


def _grouped_loss(
    torch: Any, base: Any, history: Any, labels: Any, channels: int, series: int
) -> Any:
    """Fits quantiles with target labels excluded from known future inputs."""
    device = base.model.device
    groups = torch.arange(len(labels), device=device) // (channels * series)
    future = labels.to(device)
    targets = torch.full_like(future, float("nan"))
    targets[::channels] = future[::channels]
    # Group attention can use scheduled features, but it must never see
    # target labels or history from a different forecast origin.
    features = future.clone()
    features[::channels] = float("nan")
    result = base.model(
        context=history.to(device),
        group_ids=groups,
        future_target=targets,
        future_covariates=features,
        num_output_patches=math.ceil(
            labels.shape[1] / base.model_output_patch_size
        ),
    )
    # The native loss averages over all rows, including masked covariates.
    return result.loss * channels


def _token_loss(torch: Any, base: Any, history: Any, labels: Any) -> Any:
    """Predicts tokens at the context scale, ignoring unused decoder steps."""
    # The provider tokenizer creates its bucket boundaries and EOS on CPU.
    tokens, mask, scale = base.tokenizer.context_input_transform(history)
    # The tokenizer requires the full prediction length. For partial windows
    # remove padding and the end token to avoid teaching premature stopping.
    length = labels.shape[1]
    unused = base.model_prediction_length - length
    padded = torch.nn.functional.pad(labels, (0, unused), value=float("nan"))
    targets, _ = base.tokenizer.label_input_transform(padded, scale)
    if unused:
        targets = targets[:, :length].contiguous()
    device = base.model.device
    return base.model.model(
        input_ids=tokens.to(device),
        attention_mask=mask.to(device),
        labels=targets.to(device),
    ).loss


def provider_fit(
    base: Any,
    inputs: list[dict[str, Any]],
    horizon: int,
    settings: Any,
    folder: pathlib.Path,
) -> tuple[Any, list[float]]:
    """Trains Chronos-2 with Amazon's own method and linear schedule."""
    transformers = importlib.import_module("transformers")
    channels = 1 + len(inputs[0].get("past_covariates", {}))
    losses = []

    class _Losses(transformers.TrainerCallback):
        """Keeps the loss of every step as an average over the targets."""

        def on_log(self, *_, logs=None, **__):
            if "loss" in logs:
                losses.append(logs["loss"] * channels)

    fitted = base.fit(
        inputs,
        prediction_length=horizon,
        context_length=min(
            base.model_context_length,
            max(len(row["target"]) for row in inputs) - horizon,
        ),
        num_steps=settings.steps,
        batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        output_dir=folder,
        seed=settings.seed,
        data_seed=settings.seed,
        disable_tqdm=True,
        remove_printer_callback=True,
        callbacks=[_Losses()],
        logging_steps=1,
        optim="adamw_torch",
        tf32=False,
        bf16=False,
    )
    return fitted, losses


def fit(
    torch: Any,
    base: Any,
    family: str,
    inputs: list[dict[str, Any]],
    horizon: int,
    settings: Any,
    folder: pathlib.Path,
    usable: np.ndarray,
    group: _checkpoint_windows.Group,
    selection: _checkpoint_validation.Selection | None,
    freq: str,
) -> tuple[Any, list[float]]:
    """Trains a fresh pipeline and saves just its config and safe weights."""
    is_t5 = family == "ChronosPipeline"
    network = base.model.model if is_t5 else base.model
    network.float().train()
    merge = None
    if settings.lora_rank is not None:
        merge = _chronos_lora.attach(torch, network, settings.lora_rank)
    parameters = [p for p in network.parameters() if p.requires_grad]
    rng = np.random.default_rng(settings.seed)
    optimizer = torch.optim.AdamW(
        parameters, lr=settings.learning_rate, weight_decay=0.01
    )

    def score(history: Any, labels: Any, channels: int) -> Any:
        if is_t5:
            return _token_loss(torch, base, history, labels)
        if family in ("Chronos2Pipeline", "Chronos3Pipeline"):
            series = len(inputs) if settings.cross_learning else 1
            return _grouped_loss(torch, base, history, labels, channels, series)
        return network(
            context=history.to(settings.device),
            target=labels.to(settings.device),
        ).loss

    measure = _chronos_scores.held_out(
        torch, base, family, settings.cross_learning, freq, score
    )

    @torch.no_grad()
    def evaluate(step: int) -> bool:
        if selection is None or not selection.due(step, settings.steps):
            return False
        network.eval()
        channels = 1 + len(inputs[0].get("past_covariates", {}))
        size = max(1, settings.batch_size // channels)
        total, count = 0.0, 0
        for cut in selection.cuts:
            scored = np.arange(len(inputs))
            if not settings.cross_learning:
                scored = scored[usable[:, cut]]
            count += len(scored)
            for start in range(0, len(scored), size):
                rows = scored[start : start + size]
                batch = _pack(
                    torch,
                    inputs,
                    base.model_context_length,
                    horizon,
                    rows,
                    np.full(len(rows), cut),
                    channels,
                )
                total += len(rows) * measure(*batch).item()
        network.train()
        return selection.observe(total / count, parameters, step)

    evaluate(0)
    losses = []
    for step in range(1, settings.steps + 1):
        history, labels, channels = _batch(
            torch,
            rng,
            inputs,
            base.model_context_length,
            horizon,
            settings.batch_size,
            settings.cross_learning,
            group,
        )
        optimizer.zero_grad(set_to_none=True)
        loss = score(history, labels, channels)
        if not torch.isfinite(loss).item():
            raise ValueError("Training produced a non-finite loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters, max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(loss.item())
        if evaluate(step):
            break
    if selection is not None:
        selection.restore(parameters)
    network.eval()
    if merge is not None:
        merge()
    network.save_pretrained(folder / "finetuned-ckpt", safe_serialization=True)
    return base, losses
