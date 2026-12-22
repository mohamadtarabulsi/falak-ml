# SPDX-License-Identifier: SUL-1.0
"""Loads numeric observations with explicit decision and publication times."""

from collections import abc
import dataclasses
import datetime
import os
import typing

import numpy as np
from numpy import typing as npt

from falak_ml import _csv
from falak_ml import schema as feature_schema
from falak_ml.cv import intervals
from falak_ml.cv import lookahead

_Path = str | os.PathLike[str]
_Value = typing.TypeVar("_Value")
_TIME_FIELDS = ("decision_time", "available_at", "label_end")

parse_time = _csv.parse_time
number = _csv.number
column_names = _csv.column_names
iter_rows = _csv.iter_rows


@dataclasses.dataclass(frozen=True, eq=False)
class Dataset:
    """Observations in CSV order, with all timestamps normalized to UTC.

    Attributes:
        decision_times: Nondecreasing prediction times, including ties.
        available_at: When the last selected input became known for each row.
        label_ends: Inclusive resolution times, empty for unlabeled data.
        features: Column names in the order requested by the caller.
        target: Outcome column name, or None for unlabeled data.
        x: Float matrix with one row per decision and one column per feature.
        y: One-dimensional float outcomes, or None for unlabeled data.
        schema: Ordered feature identities and domains, if supplied.
        feature_times: UTC publication times aligned with x in schema mode.
            Empty when only row-level availability was supplied.
    """

    decision_times: tuple[datetime.datetime, ...]
    available_at: tuple[datetime.datetime, ...]
    label_ends: tuple[datetime.datetime, ...]
    features: tuple[str, ...]
    target: str | None
    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64] | None
    schema: feature_schema.FeatureSchema | None = None
    feature_times: tuple[tuple[datetime.datetime, ...], ...] = ()


def _field(
    row: abc.Mapping[str, str], name: str, parse: abc.Callable[[str], _Value]
) -> _Value:
    """Identifies malformed input without reproducing the cell contents."""
    try:
        return parse(row[name])
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def _check_time(
    name: str,
    published: datetime.datetime,
    decision: datetime.datetime,
    available: datetime.datetime,
) -> None:
    if published >= decision:
        raise lookahead.LookaheadError(
            f"{name}__available_at must precede decision_time"
        )
    if published > available:
        raise lookahead.LookaheadError(
            f"{name}__available_at is later than row available_at"
        )
    if available >= decision:
        raise lookahead.LookaheadError(
            "available_at must precede decision_time"
        )


def feature_time(
    row: abc.Mapping[str, str],
    feature: feature_schema.Feature,
    *,
    decision: datetime.datetime,
    available: datetime.datetime,
) -> datetime.datetime:
    """Checks a feature's declared identity and publication time.

    Args:
        row: CSV fields for one observation.
        feature: Required source, version and unit.
        decision: Time of the prediction.
        available: Row-level availability, covering all selected features.

    Returns:
        The publication instant in UTC.

    Raises:
        ValueError: Invalid identity or timestamp.
        lookahead.LookaheadError: A publication breaches an availability bound.
    """
    feature.check_identity(row)
    column = feature.columns[0]
    if column not in row:
        raise ValueError(f"Missing column: {column}")
    published = _field(row, column, parse_time)
    _check_time(
        feature.name,
        published,
        intervals.utc(decision),
        intervals.utc(available),
    )
    return published


def _check_names(
    schema: feature_schema.FeatureSchema, names: tuple[str, ...]
) -> None:
    if (
        not isinstance(schema, feature_schema.FeatureSchema)
        or schema.names != names
    ):
        raise ValueError("Feature names and order must match the schema")


def _check_target_name(target: str | None) -> None:
    """Keeps numeric feature metadata out of the outcome column."""
    if isinstance(target, str) and target.endswith(
        feature_schema.metadata_columns("")
    ):
        raise ValueError("The target cannot be a feature metadata column")


def validate_schema(data: Dataset) -> None:
    """Rechecks schema constraints on an in-memory dataset before model use.

    Args:
        data: Dataset with numeric inputs and row-level chronology checked.

    Raises:
        ValueError: Missing or inconsistent feature metadata or domain.
        lookahead.LookaheadError: A publication breaches an availability bound.
    """
    _check_target_name(data.target)
    if data.schema is None:
        _check_plain_metadata({}, data.features)
        if data.feature_times:
            raise ValueError("Feature times require a schema")
        return
    _check_names(data.schema, data.features)
    if len(data.feature_times) != len(data.x):
        raise ValueError("Expected feature times for each observation")
    for index, times in enumerate(data.feature_times):
        if len(times) != len(data.features):
            raise ValueError("Expected a publication time for each feature")
        decision = intervals.utc(data.decision_times[index])
        available = intervals.utc(data.available_at[index])
        for column, feature in enumerate(data.schema.features):
            feature.check_value(data.x[index, column])
            _check_time(
                feature.name, intervals.utc(times[column]), decision, available
            )


def check_target_leakage(data: Dataset) -> None:
    """Rejects exact copies of varying outcomes and binary encodings.

    For arbitrary two-valued codes, require repeated observations of each
    class. Otherwise any two distinct feature values could look like a code.

    Args:
        data: Training observations with aligned, finite features and targets.

    Raises:
        ValueError: Missing target or a feature that reproduces the outcomes.
    """
    if data.y is None:
        raise ValueError("Checking target leakage requires labeled data")
    if data.y.size == 0 or np.all(data.y == data.y[0]):
        return
    binary = np.isin(data.y, (0, 1)).all()
    ones = data.y == 1
    repeated = 2 <= np.count_nonzero(ones) <= len(data.y) - 2
    for column, name in enumerate(data.features):
        values = data.x[:, column]
        if np.array_equal(values, data.y):
            raise ValueError(f"Feature {name} is an exact copy of the target")
        if not binary:
            continue
        if np.array_equal(values, ~ones):
            raise ValueError(
                f"Feature {name} is the binary complement of the target"
            )
        if repeated:
            positive, negative = values[ones], values[~ones]
            if (
                positive[0] != negative[0]
                and np.all(positive == positive[0])
                and np.all(negative == negative[0])
            ):
                raise ValueError(
                    f"Feature {name} exactly encodes the binary target"
                )


def _check_plain_metadata(
    row: abc.Mapping[str, str], names: tuple[str, ...]
) -> None:
    """Prevents a missing schema from silently disabling declared checks."""
    for name in names:
        if name.endswith(feature_schema.metadata_columns("")):
            raise ValueError(f"Feature metadata requires a schema: {name}")
        for column in feature_schema.metadata_columns(name):
            if column in row:
                raise ValueError(
                    f"Feature metadata requires a schema: {column}"
                )


def read_csv(
    path: _Path,
    *,
    features: abc.Sequence[str],
    target: str | None = "target",
    schema: feature_schema.FeatureSchema | None = None,
) -> Dataset:
    """Loads time-ordered observations for training or inference.

    Each row declares a decision_time and a strictly earlier available_at
    for the latest input. Labeled rows also declare a label_end at or after
    the decision. Provenance fields for a selected feature require a schema.
    Unrelated columns are ignored.

    Args:
        path: UTF-8 CSV with a single header row.
        features: Distinct numeric columns in the desired matrix order.
        target: Numeric outcome column. Use None to skip outcomes and
            label_end for inference.
        schema: Optional definitions in feature order. Requires publication
            time, source, version and unit for each selected feature.

    Returns:
        Aligned UTC times and float64 arrays in the original row order.

    Raises:
        OSError: The input cannot be read.
        ValueError: Invalid columns, data, chronology or label interval.
        lookahead.LookaheadError: An input was unavailable at decision time.
    """
    names = column_names(features)
    if not names or set(names).intersection(_TIME_FIELDS):
        raise ValueError("Use at least one feature and exclude time columns")
    _check_target_name(target)
    fields = _TIME_FIELDS[:2] if target is None else (*_TIME_FIELDS, target)
    if schema is not None:
        _check_names(schema, names)
        fields += schema.columns
    decisions, available, ends, inputs, outcomes = [], [], [], [], []
    feature_times = []
    for line, row in iter_rows(path, required=(*fields, *names)):
        try:
            if not decisions and schema is None:
                _check_plain_metadata(row, names)
            decision = _field(row, "decision_time", parse_time)
            known = _field(row, "available_at", parse_time)
            if decisions and decision < decisions[-1]:
                raise ValueError("decision_time must be in chronological order")
            if target is not None:
                end = _field(row, "label_end", parse_time)
                if end < decision:
                    raise ValueError("label_end precedes decision_time")
                ends.append(end)
                outcomes.append(_field(row, target, number))
            values = [_field(row, name, number) for name in names]
            if schema is not None:
                times = []
                for feature, value in zip(schema.features, values, strict=True):
                    feature.check_value(value, text=row[feature.name])
                    times.append(
                        feature_time(
                            row, feature, decision=decision, available=known
                        )
                    )
                feature_times.append(tuple(times))
            inputs.append(values)
        except lookahead.LookaheadError as error:
            raise lookahead.LookaheadError(
                f"CSV line {line}: {error}"
            ) from error
        except ValueError as error:
            raise ValueError(f"CSV line {line}: {error}") from error
        if known >= decision:
            raise lookahead.LookaheadError(
                f"CSV line {line}: available_at must precede decision_time"
            )
        decisions.append(decision)
        available.append(known)
    return Dataset(
        decision_times=tuple(decisions),
        available_at=tuple(available),
        label_ends=tuple(ends),
        features=names,
        target=target,
        x=np.asarray(inputs, dtype=np.float64),
        y=None if target is None else np.asarray(outcomes, dtype=np.float64),
        schema=schema,
        feature_times=tuple(feature_times),
    )
