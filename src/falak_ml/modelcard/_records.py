# SPDX-License-Identifier: SUL-1.0
"""Read optional run records without substituting values for missing fields."""

import dataclasses
import json
import pathlib
import re
import typing

Record = dict[str, object]


@dataclasses.dataclass(frozen=True, slots=True)
class Run:
    """Source records for a single model card.

    Attributes:
        manifest: Model description, validation steps and oversight.
        walk_forward: Validation metrics and net portfolio aggregates.
        lockbox: Reserved outcomes, or None when access is withheld.
    """

    manifest: Record
    walk_forward: Record
    lockbox: Record | None


def _unique_fields(pairs: list[tuple[str, object]]) -> Record:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return record


def _reject_constant(value: str) -> typing.Never:
    raise ValueError(f"Invalid JSON number {value}")


def _read(path: pathlib.Path) -> Record:
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    # Parsing numbers as strings keeps 0.00 and 2e-3 as the run wrote them.
    try:
        data = json.loads(
            content,
            parse_float=str,
            parse_int=str,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_fields,
        )
    except ValueError as error:
        raise ValueError(f"Invalid JSON in {path.name}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return data


def _outcomes(run_dir: pathlib.Path, manifest: Record) -> Record | None:
    reservation = child(manifest, "lockbox")
    applied = reservation.get("applied")
    looks = reservation.get("look_count")
    if applied is not None and not isinstance(applied, bool):
        raise ValueError("Expected a boolean for applied")
    if looks is None:
        return None
    if not isinstance(looks, str) or not re.fullmatch(r"0|[1-9][0-9]*", looks):
        raise ValueError("Expected a nonnegative integer for look_count")
    # Check the manifest before opening the file. Reading the reserved
    # outcomes would itself expose the holdout.
    if applied is True and looks != "0":
        return _read(run_dir / "lockbox_report.json")
    return None


def read_run(run_dir: pathlib.Path) -> Run:
    """Read each file once and check available run identifiers for agreement.

    Args:
        run_dir: Directory containing the model card inputs.

    Returns:
        Run records with empty mappings for missing files and None for
        reserved outcomes that must remain unread.

    Raises:
        OSError: The directory or a present file cannot be read.
        ValueError: A file is malformed or the run identifiers disagree.
    """
    if not run_dir.is_dir():
        raise NotADirectoryError(
            f"No run folder at {run_dir}. Pass the folder that holds "
            "manifest.json and walk_forward_report.json"
        )
    manifest = _read(run_dir / "manifest.json")
    walk_forward = _read(run_dir / "walk_forward_report.json")
    lockbox = _outcomes(run_dir, manifest)
    identifiers = set()
    for record in (manifest, walk_forward, lockbox or {}):
        identifier = record.get("run_id")
        if identifier is not None:
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError("Expected a nonempty run_id")
            identifiers.add(identifier)
    if len(identifiers) > 1:
        raise ValueError("The input files refer to different runs")
    return Run(manifest, walk_forward, lockbox)


def as_record(value: object, field: str) -> Record:
    """Require an object for a nested record.

    Args:
        value: Parsed JSON element.
        field: Field name for error reporting.

    Returns:
        The original record.

    Raises:
        ValueError: The element is not an object.
    """
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {field}")
    return value


def child(record: Record, field: str) -> Record:
    """Read an optional nested object from a record.

    Args:
        record: Parent record.
        field: Object field name.

    Returns:
        The child object or an empty mapping for a missing or null value.

    Raises:
        ValueError: A present, non-null field is not an object.
    """
    value = record.get(field)
    return {} if value is None else as_record(value, field)


def cell(record: Record, field: str) -> str:
    """Convert a stored scalar to text, leaving missing cells blank.

    Args:
        record: A run record.
        field: Key of the scalar to read.

    Returns:
        The stored value as text, preserving false and zero.

    Raises:
        ValueError: A requested field contains nested data.
    """
    value = record.get(field)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, str):
        raise ValueError(f"Expected a scalar for {field}")
    return value
