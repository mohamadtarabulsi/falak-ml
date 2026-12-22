# SPDX-License-Identifier: SUL-1.0
"""Fit sequential greedy ensembles on disjoint released validation blocks."""

import math

import numpy as np
import pandas as pd

from falak_ml.forecast import _balanced, _lead_weights, automatic
from falak_ml.forecast import persistence_schema as schema

# Saved counts follow the integer rule of the model archives.
# pylint: disable=protected-access


def frames(rows):
    """Return one aligned table per candidate, preserving candidate order."""
    return {
        name: frame.reset_index(drop=True)
        for name, frame in rows.groupby("model", sort=False)
    }


def _flatten(base, prior, blends):
    """Reduce votes for earlier blends to exact base model counts."""
    counts = dict(base)
    if any(prior):
        multiple = math.lcm(
            *(
                sum(blend.values())
                for weight, blend in zip(prior, blends)
                if weight
            )
        )
        counts = {name: value * multiple for name, value in counts.items()}
        for weight, blend in zip(prior, blends):
            if weight:
                scale = weight * (multiple // sum(blend.values()))
                for name, value in blend.items():
                    counts[name] = counts.get(name, 0) + value * scale
        divisor = math.gcd(*counts.values())
        counts = {name: value // divisor for name, value in counts.items()}
    if not counts or sum(counts.values()) > 2**53:
        raise ValueError("ensemble stages exceed the exact integer vote budget")
    return counts


def _votes(rows, size, objective, blends):
    """Consider all base candidates and the frozen outputs of earlier stages."""
    if not objective.by_row:
        # A running total needs earlier leads, even those without weight.
        rows = _lead_weights.supported(rows, objective.horizon_weight)
    tables = frames(rows)
    base = next(iter(tables.values()))
    columns = [frame["prediction"] for frame in tables.values()]
    for blend in blends:
        matrix = np.column_stack([tables[name]["prediction"] for name in blend])
        columns.append(
            automatic.weighted_average(matrix, np.array(list(blend.values())))
        )
    votes = automatic.select_weights(
        np.column_stack(columns),
        base["actual"].to_numpy(),
        base["reference"].to_numpy(),
        size,
        objective,
        (
            _balanced.Groups.from_rows(base, objective.horizon_weight)
            if objective.balanced
            or objective.by_row
            or objective.horizon_weight is not None
            else None
        ),
    )
    base_votes = {
        name: int(count) for name, count in zip(tables, votes) if count
    }
    prior_votes = list(map(int, votes[len(tables) :]))
    return base_votes, prior_votes


def select(rows, size, objective, stages):
    """Learn stages in order, holding out the last block for evaluation."""
    if stages is None:
        return rows, _votes(rows, size, objective, [])[0], None
    origins = pd.DatetimeIndex(rows["origin"].unique()).sort_values()
    if len(origins) != sum(stages):
        raise ValueError("incomplete ensemble stages")
    blends = []
    records = []
    start = 0
    for count in stages[:-1]:
        stop = start + count
        selected = origins[start:stop]
        block = rows.loc[rows["origin"].isin(selected)]
        released = max(block["available_at"].max(), block["ds"].max())
        if released >= origins[stop]:
            raise ValueError(
                "stage labels must be released before the next stage"
            )
        base, prior = _votes(block, size, objective, blends)
        counts = _flatten(base, prior, blends)
        records.append(
            {
                "windows": count,
                "first_origin": str(selected[0]),
                "last_origin": str(selected[-1]),
                "released_through": str(released),
                "counts": counts,
                "base_votes": base,
                "prior_votes": prior,
            }
        )
        blends.append(counts)
        start = stop
    evaluation = rows.loc[rows["origin"].isin(origins[start:])]
    if objective.metric == "wape" or objective.by_row:
        # The untouched reporting block may have an undefined denominator
        # even when every earlier blend was well defined.
        objective.leaderboard(evaluation)
    return evaluation.reset_index(drop=True), blends[-1], records


_DATES = ("first_origin", "last_origin", "released_through")
_KEYS = {"windows", *_DATES, "counts", "base_votes", "prior_votes"}


def _valid_votes(votes, members):
    """Check an integer vote table against the original candidate names."""
    return (
        isinstance(votes, dict)
        and votes.keys() <= set(members)
        and all(
            schema._integer(value) and value > 0 for value in votes.values()
        )
        and sum(votes.values()) <= 2**53
    )


def _released(record, boundary):
    """Read when one stage was released, after the stage before it."""
    if not all(isinstance(record[key], str) for key in _DATES):
        raise ValueError("invalid ensemble stage dates")
    first, last, released = (pd.Timestamp(record[key]) for key in _DATES)
    windows = record["windows"]
    if (
        any(value.tz is not None for value in (first, last, released))
        or not boundary < first <= last <= released
        or not schema._integer(windows)
        or windows <= 0
        or (windows == 1) != (first == last)
    ):
        raise ValueError("invalid ensemble stage order")
    return released


def _valid_prior(votes, count):
    """Check one vote, possibly zero, for each earlier blend."""
    return (
        isinstance(votes, list)
        and len(votes) == count
        and all(schema._integer(v) and 0 <= v <= 2**53 for v in votes)
    )


def _check_votes(record, members, blends):
    """Recompute the base model counts from the votes of one stage."""
    base, prior = record["base_votes"], record["prior_votes"]
    if (
        not _valid_votes(base, members)
        or not _valid_votes(record["counts"], members)
        or not _valid_prior(prior, len(blends))
        or not (base or any(prior))
        or _flatten(base, prior, blends) != record["counts"]
    ):
        raise ValueError("invalid ensemble stage votes")


def decode(records, members, counts, validation):
    """Check stored votes against release order and deployed counts."""
    if records is None:
        return None
    if not isinstance(records, list) or not records or validation.empty:
        raise ValueError("invalid ensemble stages")
    blends = []
    boundary = pd.Timestamp.min
    for record in records:
        if not isinstance(record, dict) or record.keys() != _KEYS:
            raise ValueError("invalid ensemble stage schema")
        boundary = _released(record, boundary)
        _check_votes(record, members, blends)
        blends.append(record["counts"])
    if blends[-1] != counts or not boundary < validation["origin"].min():
        raise ValueError("ensemble stages disagree with evaluation")
    return records
