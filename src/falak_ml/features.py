# SPDX-License-Identifier: SUL-1.0
"""Adds trailing features to time-stamped CSV observations."""

import collections
from collections import abc
import csv
import datetime
import math
import numbers
import os
import typing
from urllib import parse

from falak_ml import _output
from falak_ml import dataset
from falak_ml import schema as feature_schema
from falak_ml.cv import lookahead

_Path = str | os.PathLike[str]


class _Provenance(typing.NamedTuple):
    """The numeric input, optional group identifier and computed feature."""

    inputs: tuple[feature_schema.Feature, ...]
    result: feature_schema.Feature


class _Observation(typing.NamedTuple):
    """A value and the times needed to check its use in a window."""

    value: float
    decision: datetime.datetime
    available: datetime.datetime
    row_available: datetime.datetime


def _identity(feature: feature_schema.Feature) -> str:
    """Escapes separators so distinct input identities cannot alias."""
    name, source, version, unit = (
        parse.quote(part, safe="")
        for part in (
            feature.name,
            feature.source,
            feature.version,
            feature.unit,
        )
    )
    return f"{name}@{source}:{version}:{unit}"


def rolling_source(
    formula: str,
    column: feature_schema.Feature,
    window: int,
    group_by: feature_schema.Feature | None = None,
) -> str:
    """Builds the source identifier for a rolling feature's schema entry.

    Args:
        formula: Stable formula identifier. Change it when the code changes.
        column: Schema entry for the numeric input.
        window: Number of observations, including the current row.
        group_by: Optional schema entry for the series identifier.

    Returns:
        A string binding the formula and window to the input identities.

    Raises:
        ValueError: Invalid formula identifier or window length.
    """
    if (
        not isinstance(formula, str)
        or not formula
        or formula != formula.strip()
        or not formula.isprintable()
    ):
        raise ValueError("Use a nonempty, printable and trimmed formula ID.")
    _check_window(window)
    group = "" if group_by is None else f",{_identity(group_by)}"
    encoded = parse.quote(formula, safe="")
    return f"{encoded}({_identity(column)},{window}{group})"


def _check_window(window: int) -> None:
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError("window must be a positive integer.")


def _provenance(
    schema: feature_schema.FeatureSchema | None,
    formula: str | None,
    column: str,
    group_by: str | None,
    window: int,
    name: str,
) -> _Provenance | None:
    """Verifies the declared recipe before reading any data."""
    if schema is None:
        if formula is not None:
            raise ValueError("A formula ID requires a schema.")
        return None
    if not isinstance(schema, feature_schema.FeatureSchema):
        raise ValueError("Pass a FeatureSchema or load one with schema.load().")
    if formula is None:
        raise ValueError("A schema requires a formula ID.")
    fields = {entry.name: entry for entry in schema.features}
    try:
        value = fields[column]
        group = None if group_by is None else fields[group_by]
        result = fields[name]
    except KeyError as error:
        raise ValueError(f"Missing schema entry for {error}.") from error
    expected = rolling_source(formula, value, window, group)
    if result.source != expected:
        raise ValueError(f"Expected source {expected!r} for {name!r}.")
    return _Provenance((value,) if group is None else (value, group), result)


def _observation(
    row: dict[str, str],
    column: str,
    location: str,
    provenance: _Provenance | None,
) -> _Observation:
    """Checks each input at its own decision, including warm-up rows."""
    try:
        value = dataset.number(row[column])
        decision = dataset.parse_time(row["decision_time"])
        available = dataset.parse_time(row["available_at"])
        if available >= decision:
            raise lookahead.LookaheadError(
                "available_at must precede decision_time."
            )
        latest = available
        if provenance:
            provenance.inputs[0].check_value(value, text=row[column])
            for group in provenance.inputs[1:]:
                # Categorical group keys have no numeric bounds.
                if group.minimum is not None or group.maximum is not None:
                    text = row[group.name]
                    group.check_value(dataset.number(text), text=text)
            latest = max(
                dataset.feature_time(
                    row, feature, decision=decision, available=available
                )
                for feature in provenance.inputs
            )
    except lookahead.LookaheadError as error:
        raise lookahead.LookaheadError(f"{location}: {error}") from error
    except ValueError as error:
        raise ValueError(f"{location}: {error}") from error
    return _Observation(value, decision, latest, available)


def _check_names(
    column: str, name: str, group_by: str | None, target: str | None
) -> None:
    """Keeps outcome information out of both inputs and group membership."""
    fields = [name, column]
    if group_by is not None:
        fields.append(group_by)
    if target is not None:
        fields.append(target)
    for field in fields:
        if (
            not isinstance(field, str)
            or not field
            or field != field.strip()
            or not field.isprintable()
        ):
            raise ValueError(
                "Use nonempty, printable and trimmed column names."
            )
        if field.endswith(feature_schema.metadata_columns("")):
            raise ValueError("Column names cannot use metadata suffixes.")
    excluded = {"label_end"}
    if target is not None:
        excluded.add(target)
    if column in excluded or group_by in excluded or name in excluded:
        raise ValueError(
            "Feature names, column and group_by cannot use the target or "
            "label_end."
        )


def _rows(
    source: _Path,
    history: _Path | None,
    required: abc.Sequence[str],
    provenance: _Provenance | None,
) -> abc.Iterator[tuple[bool, int, dict[str, str]]]:
    """Marks prior rows and rejects dropping provenance from either file."""
    for prior, path in ((True, history), (False, source)):
        if path is None:
            continue
        first = True
        for line, row in dataset.iter_rows(path, required=required):
            if first and provenance is None:
                suffixes = feature_schema.metadata_columns("")
                if any(field.endswith(suffixes) for field in row):
                    raise ValueError("Feature metadata requires a schema.")
            first = False
            yield prior, line, row


def _group_key(row: dict[str, str], group_by: str | None, location: str) -> str:
    """Keeps accidental whitespace from splitting one series into two."""
    if group_by is None:
        return ""
    key = row[group_by]
    if not key.strip():
        raise ValueError(f"{location}: empty group in {group_by!r}.")
    if key != key.strip() or not key.isprintable():
        raise ValueError(
            f"{location}: group in {group_by!r} must be printable and trimmed."
        )
    return key


def _windows(
    source: _Path,
    *,
    history: _Path | None,
    column: str,
    window: int,
    group_by: str | None,
    provenance: _Provenance | None,
) -> abc.Iterator[
    tuple[int, dict[str, str], tuple[float, ...], datetime.datetime]
]:
    """Yields complete histories with the current row and latest input time."""
    required = ["decision_time", "available_at", column]
    if group_by is not None:
        required.append(group_by)
    if provenance:
        for feature in provenance.inputs:
            required.extend(feature.columns)
    histories: dict[str, collections.deque[_Observation]] = (
        collections.defaultdict(lambda: collections.deque(maxlen=window))
    )
    previous_output = None
    for prior, line, row in _rows(source, history, required, provenance):
        location = f"History line {line}" if prior else f"Source line {line}"
        key = _group_key(row, group_by, location)
        series = histories[key]
        current = _observation(row, column, location, provenance)
        if series and current.decision <= series[-1].decision:
            raise ValueError(
                f"{location}: decision_time must strictly increase within "
                "each series, including from history to source."
            )
        series.append(current)
        if prior:
            continue
        if len(series) < window:
            if history is not None:
                group = f" for {group_by}={key!r}" if group_by else ""
                raise ValueError(
                    f"{location}: insufficient history{group}. "
                    f"Found {len(series) - 1} prior observations, "
                    f"need {window - 1}."
                )
            continue
        if previous_output is not None and current.decision < previous_output:
            raise ValueError(
                f"{location}: output decision_time must be in chronological "
                "order across groups."
            )
        previous_output = current.decision
        values = tuple(item.value for item in series)
        # Preserve later publication of unrelated inputs on the current row.
        latest = max(item.available for item in series)
        row["available_at"] = max(latest, current.row_available).isoformat()
        yield line, row, values, latest


def _append_feature(
    row: dict[str, str],
    name: str,
    result: float,
    latest: datetime.datetime,
    provenance: _Provenance | None,
) -> None:
    """Adds the computed value and its own publication time, if tracked."""
    try:
        value = float(result)
    except (TypeError, OverflowError) as error:
        raise ValueError(f"{name!r} must be a finite float.") from error
    if not math.isfinite(value):
        raise ValueError(f"{name!r} must be finite.")
    if isinstance(result, numbers.Integral) and int(value) != int(result):
        raise ValueError(f"{name!r} would round to a different integer.")
    # Preserve exact integer digits even when the shortest spelling of a
    # large float names a different integer.
    row[name] = str(int(value)) if abs(value) >= 2**53 else str(value)
    if provenance:
        field = provenance.result
        field.check_value(value)
        identity = (latest.isoformat(), field.source, field.version, field.unit)
        row.update(zip(field.columns, identity, strict=True))


def add_rolling_feature(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    column: str,
    name: str,
    window: int,
    transform: abc.Callable[[tuple[float, ...]], float],
    group_by: str | None = None,
    target: str | None = "target",
    history: str | os.PathLike[str] | None = None,
    schema: feature_schema.FeatureSchema | None = None,
    formula: str | None = None,
) -> int:
    """Writes one feature per complete trailing window in input order.

    Decision times must increase strictly per series and be nondecreasing
    across all emitted rows. Inputs must give timezone-aware decision_time
    and available_at timestamps.
    Output preserves other fields and advances available_at to cover the
    latest dependency of the new feature. Times are compared in UTC.

    Args:
        source: Path to a UTF-8 CSV with a header.
        output: New CSV path on a filesystem supporting hard links.
        column: Numeric input known before each decision.
        name: New column to append to the CSV.
        window: Number of observations, including the current row.
        transform: Function of the window's values from oldest to newest.
            Use only these values and return one finite number.
        group_by: Optional column of printable, trimmed series identifiers.
        target: Outcome column to exclude from inputs and group keys. Pass
            None for unlabeled data. The label_end field is always excluded.
        history: Optional CSV of earlier raw observations. Provide at least
            window - 1 prior rows per source series, with the same input,
            timestamp and group columns. Other columns can differ.
        schema: Required for CSVs with feature metadata. Include the input,
            group key if used and result. Use rolling_source for its source.
        formula: Set exactly when using a schema. Identifies the transform
            and its revision, e.g. "signal_gap.v1".

    Returns:
        Number of source rows written. With history, every source row is
        included. Without it, the first window - 1 rows per series are skipped.

    Raises:
        ValueError: Invalid settings, schema, data or no complete window.
        lookahead.LookaheadError: An input was unavailable at decision time.
        OSError: A path cannot be read or written, or output already exists.
    """
    _check_window(window)
    _check_names(column, name, group_by, target)
    provenance = _provenance(schema, formula, column, group_by, window, name)
    windows = _windows(
        source,
        history=history,
        column=column,
        window=window,
        group_by=group_by,
        provenance=provenance,
    )
    written = 0
    with (
        _output.create_many(output) as pending,
        pending[0].open("w", encoding="utf-8", newline="") as stream,
    ):
        writer = None
        for line, row, values, latest in windows:
            if writer is None:
                columns = [name]
                if provenance:
                    columns.extend(provenance.result.columns)
                if set(columns).intersection(row):
                    raise ValueError(f"Column or metadata for {name!r} exists.")
                writer = csv.DictWriter(stream, fieldnames=[*row, *columns])
                writer.writeheader()
            try:
                result = transform(values)
                _append_feature(row, name, result, latest, provenance)
            except ValueError as error:
                raise ValueError(f"Source line {line}: {error}") from error
            writer.writerow(row)
            written += 1
        if not written:
            raise ValueError(f"Need at least {window} rows in one series.")
    return written
