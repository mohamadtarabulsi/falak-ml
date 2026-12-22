# SPDX-License-Identifier: SUL-1.0
"""Pools released lag windows for boosters at a common forecast issue."""

# Reuses validated fitted IDs and prepared lag blocks.
# pylint: disable=protected-access

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _ragged
from falak_ml.forecast import _staggered_training as training
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.fitted import (
    FittedRegression,
    PreparedRegression,
    _training_leads,
)
from falak_ml.forecast.panel import _series_ids, _timestamps

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class Delayed:
    """Forecasts each delay cohort from the same issue date."""

    origin: pd.Timestamp
    models: dict[int, FittedRegression]

    def predict(
        self, horizon: int | None = None, *, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Selects the requested leads relative to issuance for each cohort."""
        if horizon is not None:
            horizon = _validation.positive(horizon, "horizon")
        source = None
        if future is not None:
            source = read_data(future).copy()
            source["unique_id"] = _series_ids(source)
            expected = {
                key for model in self.models.values() for key in model._ids
            }
            if set(source["unique_id"]) != expected:
                raise ValueError("Expected exactly the fitted future IDs")
        parts = []
        for gap, model in self.models.items():
            features = None
            if source is not None:
                features = source[source["unique_id"].isin(model._ids)]
            steps = None if horizon is None else horizon + gap
            output = model.predict(steps, future=features)
            output["origin"] = self.origin
            output["horizon"] -= gap
            output["bridge"] = gap
            parts.append(output)
        return pd.concat(parts).sort_values(_KEYS, ignore_index=True)


@dataclasses.dataclass(frozen=True)
class Cohort:
    """Fits on the full visible panel and forecasts IDs with one delay."""

    prepared: PreparedRegression
    members: list[str]
    gap: int
    cutoff: pd.Timestamp
    releases: pd.Series

    def issues(self) -> pd.Series:
        """Maps the end of each lag window to the actual historical issue."""
        mappings = []
        for block in self.prepared._groups:
            row = block.training
            mappings.append(pd.Series(row.availability_dates, index=row.dates))
        all_dates = pd.concat(mappings)
        return all_dates[~all_dates.index.duplicated()]


def _prepare(history, fields, latest, model, gap, leads, sample_weight, origin):
    """Offsets each block's ID positions when pooling different end dates."""
    groups = training.groups(history, fields, latest, model, gap, sample_weight)
    blocks = []
    ids = []
    for end, rows in groups.items():
        for block in rows:
            blocks.append(
                dataclasses.replace(block, positions=block.positions + len(ids))
            )
        ids.extend(latest.index[latest["ds"] == end])
    return PreparedRegression(
        model,
        fields,
        tuple(ids),
        tuple(lead + gap for lead in leads),
        blocks,
        origin,
        latest.loc[ids, "y"].to_numpy(),
    )


def cohorts(
    source,
    model,
    size,
    issue,
    *,
    horizon,
    freq,
    known,
    known_by_horizon,
    static,
    categorical,
    past,
    sample_weight,
) -> abc.Iterator[Cohort]:
    """Builds one lead-specific training pool per observed release delay."""
    if model.strategy == "recursive":
        raise ValueError("Use a direct or stacked model with issue_at")
    leads = _training_leads(horizon, model.strategy)
    if leads[-1] > size:
        raise ValueError("validation_size must cover the longest lead")
    frame, schema = _ragged.checked_history(
        source,
        freq,
        known,
        static,
        categorical,
        past,
        sample_weight=sample_weight,
    )
    plan = horizon_features.normalize(
        known_by_horizon, schema.known, leads, model.strategy
    )
    history, fields = training.prefix(frame, schema, issue, model.spec.width)
    latest = history.drop_duplicates("unique_id", keep="last").set_index(
        "unique_id"
    )
    if len(latest) != frame["unique_id"].nunique():
        raise ValueError("Every ID needs enough released history at issue_at")
    gaps = training.gaps(latest, issue, freq)
    if size >= latest["n_train"].max():
        raise ValueError("validation_size must leave earlier training dates")
    cutoff = pd.date_range(
        end=latest["ds"].max(), periods=size, freq=_frequencies.rule(freq)
    )[0]
    releases = history.set_index(_KEYS)["available_at"]
    for gap, members in gaps.groupby(gaps).groups.items():
        gap = int(gap)
        shifted = tuple((lead + gap, names) for lead, names in plan)
        adjusted = dataclasses.replace(fields, known_by_horizon=shifted)
        prepared = _prepare(
            history,
            adjusted,
            latest,
            model,
            gap,
            leads,
            sample_weight,
            latest.loc[members[0], "origin"],
        )
        yield Cohort(prepared, list(members), gap, cutoff, releases)


def timestamp(value) -> pd.Timestamp:
    """Parses the issue on the same UTC timeline as the history."""
    return _timestamps(pd.Series([value], name="issue_at")).iloc[0]
