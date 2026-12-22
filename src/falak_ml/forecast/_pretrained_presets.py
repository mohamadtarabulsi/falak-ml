# SPDX-License-Identifier: SUL-1.0
"""Pick the published model that leads each pretrained preset."""

import importlib.util

from falak_ml.forecast import hub

NAME = "chronos"
_CHECKPOINTS = {
    "pretrained_fast": "amazon/chronos-3-mini",
    "pretrained": "amazon/chronos-3-small",
    "pretrained_ensemble": "amazon/chronos-3-small",
    "best": "amazon/chronos-3-base",
}
_LARGE = "amazon/chronos-3-large"
PRESETS = tuple(_CHECKPOINTS)


def leads(preset) -> bool:
    """Returns whether a preset prefers a published model."""
    return isinstance(preset, str) and preset in _CHECKPOINTS


def available() -> bool:
    """Returns whether the chronos extra is installed."""
    return importlib.util.find_spec("chronos") is not None


def _on_gpu() -> bool:
    """Returns whether PyTorch can use a CUDA device."""
    torch = importlib.import_module("torch")
    return torch.cuda.is_available()


def _checkpoint(preset: str) -> str:
    """Uses the largest weights only where they run in reasonable time."""
    if preset == "best" and _on_gpu():
        return _LARGE
    return _CHECKPOINTS[preset]


def model(preset: str, series: int, **options) -> hub.HubModel:
    """Selects pinned weights, which download when validation starts.

    Panels are read in one pass. That beat reading each series alone on
    public data, and averaging both readings doubled the work for no gain.
    With inputs, each series is read alone. Shared readings raised the error
    of made-up stores with promotions by a tenth or more.
    A computer with NVIDIA GPUs splits the series over all of them.
    """
    if available() and _on_gpu():
        options = {"devices": "all"} | options
    alone = series == 1 or options.get("covariates", False)
    return hub.hub_model(
        NAME,
        _checkpoint(preset),
        cross_learning=not alone,
        fast=True,
        **options,
    )
