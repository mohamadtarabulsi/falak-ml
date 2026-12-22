# SPDX-License-Identifier: SUL-1.0
"""Scores held-out windows during Chronos training."""

from collections import abc
import functools
from typing import Any

from falak_ml.forecast import _pretrained_gaps
from falak_ml.forecast.chronos import _daily, _joint_options


def _forecast_loss(
    torch: Any,
    base: Any,
    options: dict[str, Any],
    freq: str,
    history: Any,
    labels: Any,
    channels: int,
) -> Any:
    """Scores the forecast that chronos_model returns for Chronos-3.

    It repeats short histories, mirrors them and averages in a forecast of
    the differences of a trend. The network's loss on the plain history
    leaves all of that out, so it can prefer weights that forecast worse.
    """
    # A forecast reads its gaps filled. The loss still ignores them.
    targets = _pretrained_gaps.close(history[::channels].numpy(), freq)
    items = [
        {
            "target": target,
            "past_covariates": dict(enumerate(past[1:].numpy())),
            "future_covariates": dict(enumerate(future[1:].numpy())),
        }
        for target, past, future in zip(
            targets,
            history.split(channels),
            labels.split(channels),
            strict=True,
        )
    ]
    forecast = torch.cat(
        base.predict(
            items,
            prediction_length=labels.shape[1],
            batch_size=len(history),
            **options,
        )
    ).cpu()
    # The quantile loss of training, averaged over the requested steps.
    normalize = base.model.instance_norm
    _, scale = normalize(history[::channels])
    actual = normalize(labels[::channels], scale)[0][:, None]
    error = actual - normalize(forecast.flatten(1), scale)[0].view_as(forecast)
    levels = torch.tensor(base.quantiles)[:, None]
    loss = 2 * (error * ((error <= 0).float() - levels)).abs()
    # As in the training loss, a blank label adds nothing.
    return loss.nansum(1).mean()


def held_out(
    torch: Any,
    base: Any,
    family: str,
    cross_learning: bool,
    freq: str,
    loss: abc.Callable[..., Any],
) -> abc.Callable[..., Any]:
    """Picks the score that describes the forecast of the tuned weights.

    Args:
        torch: PyTorch module.
        base: Provider pipeline whose network is being trained.
        family: Class name of the pipeline.
        cross_learning: Whether series share information.
        freq: Pandas calendar frequency of the steps.
        loss: Training loss, which every other family keeps.
    """
    if family != "Chronos3Pipeline":
        return loss
    options = _joint_options(family, base, _daily(freq), False)
    options["cross_learning"] = cross_learning
    return functools.partial(_forecast_loss, torch, base, options, freq)
