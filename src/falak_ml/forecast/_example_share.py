# SPDX-License-Identifier: SUL-1.0
"""Explains why publication times leave too few past dates to learn from."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING
import warnings

import numpy as np

if TYPE_CHECKING:
    from falak_ml.forecast._pooled import Training

# Fewer usable examples than this share point to wrong publication times.
_SMALL = 0.1


def _origin(group: Training, lead: int) -> str:
    """Says how far the forecast origin lies from the date to forecast."""
    wait = 0
    if group.cutoffs is not None:
        # Late values move every origin on, but not the date.
        wait = int(np.searchsorted(group.dates, group.cutoffs[0]))
    before = lead - 1 - wait
    if not before:
        return "the date itself"
    count = "1 period" if abs(before) == 1 else f"{abs(before)} periods"
    side = "before" if before > 0 else "after"
    return f"{count} {side} the date"


def _cause(groups: abc.Sequence[Training], lead: int) -> str:
    """Names the publication time that rules out most past dates."""
    left = {
        clock: sum(
            dataclasses.replace(group, **{clock: None}).eligible(lead)[0]
            for group in groups
        )
        for clock in ("releases", "known_at")
    }
    if left["known_at"] > left["releases"]:
        return (
            "Their known_at falls on or after the forecast origin, "
            f"{_origin(groups[0], lead)}. "
            "See docs/published-data.md for inputs that change over time or "
            "were measured afterwards. If only some inputs are published that "
            "late, leave them out of this lead with known_by_horizon"
        )
    return (
        "Their y came out later after its date than the newest values did "
        "(available_at). If the newest were early by chance, give them the "
        "usual delay"
    )


def check(groups: abc.Sequence[Training], lead: int, count: int) -> None:
    """Refuses a lead without examples and warns about a tiny share.

    Args:
        groups: Histories that the model trains on.
        lead: Number of periods between the last lag and the target.
        count: Examples whose lags and inputs were public in time.
    """
    possible = sum(
        len(group.targets) * max(group.origins.shape[1] - lead, 0)
        for group in groups
    )
    if not possible:
        raise ValueError(
            f"No training examples for lead {lead}. Supply a longer history "
            "for the lags and the forecast length"
        )
    if not count:
        raise ValueError(
            f"No training examples for lead {lead}. The {possible} past dates "
            f"can't be used. {_cause(groups, lead)}"
        )
    if count < _SMALL * possible:
        warnings.warn(
            "A model learns from fewer than one in ten past dates. The others "
            f"can't be used. {_cause(groups, lead)}",
            stacklevel=2,
        )
