# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, _generate_train_val_dfs.
# Changes: seed both draws, sample released examples before building the
# dense design and retain positively weighted examples for each lead.
"""Selects series and rows for one pooled regression estimator."""

from collections import defaultdict
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class TrainingBudget:
    """Limits the size of each estimator's training design.

    Attributes:
        max_num_items: Maximum number of series contributing training rows.
            Omit to allow every series.
        max_num_samples: Maximum number of examples per estimator. A stacked
            estimator shares one budget across all its forecast leads.
        seed: Nonnegative integer for reproducible draws without replacement.
    """

    max_num_items: int | None = None
    max_num_samples: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("max_num_items", "max_num_samples"):
            limit = getattr(self, name)
            if limit is not None:
                _validation.positive(limit, name)
        if (
            not isinstance(self.seed, (int, np.integer))
            or isinstance(self.seed, (bool, np.timedelta64))
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")


@dataclasses.dataclass
class _Part:
    """Eligible examples from one length group at a given forecast lead."""

    lead: int
    index: int
    start: int
    keep: np.ndarray
    weights: np.ndarray | None
    reserved: int | None = None

    @property
    def items(self) -> slice:
        """Locates the same series across all leads in the design."""
        return slice(self.start, self.start + len(self.keep))

    @property
    def positive(self) -> np.ndarray:
        """Identifies examples that contribute to the fitted parameters."""
        if self.weights is None:
            return self.keep
        return self.keep & (self.weights > 0)


def _select_items(parts, size, max_num_items, rng):
    """Samples series, repairing a draw that drops an entire lead."""
    if max_num_items is None or size <= max_num_items:
        return
    available = defaultdict(lambda: np.zeros(size, dtype=bool))
    for part in parts:
        available[part.lead][part.items] = part.positive.any(axis=1)
    choices = np.stack(list(available.values()))
    item_ids = pd.Index(np.flatnonzero(choices.any(axis=0)))
    if len(item_ids) > max_num_items:
        items_to_keep = item_ids.to_series().sample(
            n=int(max_num_items), random_state=rng
        )
        if not choices[:, items_to_keep].any(axis=1).all():
            items_to_keep = _cover(choices, items_to_keep, rng)
        selected = np.zeros(size, dtype=bool)
        selected[items_to_keep] = True
    else:
        selected = choices.any(axis=0)
    for part in parts:
        part.keep &= selected[part.items, None]


def _cover(choices, draw, rng):
    """Prioritizes series that cover the most remaining forecast leads."""
    selected = []
    while len(choices):
        score = choices.sum(axis=0)
        if not score.any() or len(selected) == len(draw):
            raise ValueError(
                "Cannot cover each lead with positive examples. "
                "Check sample_weight or raise max_num_items."
            )
        item = rng.choice(np.flatnonzero(score == score.max()))
        selected.append(item)
        choices = choices[~choices[:, item]]
    remaining = draw[~draw.isin(selected)]
    return selected + remaining.iloc[: len(draw) - len(selected)].tolist()


def _reserve(parts, rng):
    """Reserves one random positive example per lead across length groups."""
    by_lead = defaultdict(list)
    for part in parts:
        by_lead[part.lead].append(part)
    for lead, candidates in by_lead.items():
        counts = [np.count_nonzero(p.positive) for p in candidates]
        if not sum(counts):
            raise ValueError(f"No positive sample_weight for lead {lead}")
        draw = rng.integers(sum(counts))
        for part, count in zip(candidates, counts, strict=True):
            if draw < count:
                part.reserved = np.flatnonzero(part.positive)[draw]
                part.keep.flat[part.reserved] = False
                break
            draw -= count
    return len(by_lead)


def _select_rows(parts, max_num_samples, rng):
    """Samples the remaining eligible rows while preserving their order."""
    total = sum(np.count_nonzero(p.keep) for p in parts)
    if max_num_samples is None or total <= max_num_samples:
        return
    reserved = _reserve(parts, rng)
    if reserved > max_num_samples:
        raise ValueError("max_num_samples must cover every stacked lead")
    picks = rng.choice(
        total - reserved, int(max_num_samples) - reserved, replace=False
    )
    picks.sort()
    start = lower = 0
    for part in parts:
        stop = start + np.count_nonzero(part.keep)
        upper = np.searchsorted(picks, stop)
        if upper == lower:
            part.keep.fill(False)
        else:
            indices = np.flatnonzero(part.keep)[picks[lower:upper] - start]
            part.keep.fill(False)
            part.keep.flat[indices] = True
        if part.reserved is not None:
            part.keep.flat[part.reserved] = True
        start, lower = stop, upper


def sample(groups, segments, total, budget):
    """Returns compact slices into the sampled design before allocation."""
    if not isinstance(budget, TrainingBudget):
        raise TypeError("training_budget must be a TrainingBudget")
    limits = budget.max_num_items, budget.max_num_samples
    offsets = np.cumsum([0] + [len(group.targets) for group in groups])
    if (limits[0] is None or offsets[-1] <= limits[0]) and (
        limits[1] is None or total <= limits[1]
    ):
        return segments, total
    parts = []
    for lead, index, keep, _ in segments:
        group = groups[index]
        rows = group.origins.shape[1] - lead
        mask = (
            np.ones((len(group.targets), rows), dtype=bool)
            if keep is None
            else keep.copy()
        )
        weights = None if group.weights is None else group.weights[:, -rows:]
        parts.append(_Part(lead, index, offsets[index], mask, weights))

    rng = np.random.default_rng(int(budget.seed))
    _select_items(parts, offsets[-1], budget.max_num_items, rng)
    _select_rows(parts, budget.max_num_samples, rng)
    result = []
    total = 0
    for part in parts:
        count = np.count_nonzero(part.keep)
        if count:
            span = slice(total, total + count)
            result.append((part.lead, part.index, part.keep, span))
            total += count
    kept = {segment[0] for segment in result}
    for lead, _, _, _ in segments:
        if lead not in kept:
            raise ValueError(f"No positive sample_weight for lead {lead}")
    return result, total
