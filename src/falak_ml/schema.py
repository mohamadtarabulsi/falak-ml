# SPDX-License-Identifier: SUL-1.0
"""Defines ordered feature identities, numeric domains and CSV metadata."""

from collections import abc
import dataclasses
import decimal
import json
import math
import os

_METADATA = ("available_at", "source", "version", "unit")
_TIME_FIELDS = ("decision_time", "available_at", "label_end")


def metadata_columns(name: str) -> tuple[str, ...]:
    """Returns the four provenance column names for a feature.

    Args:
        name: Numeric feature column.

    Returns:
        Publication time, source, version and unit columns, in that order.
    """
    return tuple(f"{name}__{key}" for key in _METADATA)


def _check_text(value: str, field: str) -> None:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or not value.isprintable()
    ):
        raise ValueError(
            f"Feature {field} must be printable, nonempty and trimmed"
        )


def _check_bound(value: float | None, field: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Feature {field} must be a number")
    try:
        if not math.isfinite(value) or float(value) != value:
            raise ValueError(f"Feature {field} must be a finite float64 value")
    except OverflowError as error:
        raise ValueError(f"Feature {field} is outside float64 range") from error


def _json_float(text: str) -> float:
    """Rejects JSON limits that would change before validation sees them."""
    value = float(text)
    try:
        exact = decimal.Decimal(text)
    except decimal.InvalidOperation as error:
        raise ValueError("Schema exponent out of range") from error
    if value.is_integer() and exact == int(value):
        return value
    if (
        not math.isfinite(value)
        or decimal.Decimal(str(value)) != exact
        or (value.is_integer() and "e" not in text.lower())
    ):
        raise ValueError("Schema bound must round-trip through float64")
    return value


@dataclasses.dataclass(frozen=True)
class Feature:
    """Identifies the published series represented by one numeric input.

    Attributes:
        name: CSV column containing the numeric value.
        source: Stable identifier of the originating system or data series.
        version: Revision of the series definition or transformation.
        unit: Unit of measurement, including scale.
        minimum: Inclusive lower bound, or None for no lower bound.
        maximum: Inclusive upper bound, or None for no upper bound.
    """

    name: str
    source: str
    version: str
    unit: str
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        for key in ("name", "source", "version", "unit"):
            _check_text(getattr(self, key), key)
        if self.name in _TIME_FIELDS or self.name.endswith(
            metadata_columns("")
        ):
            raise ValueError(f"Reserved feature name: {self.name}")
        _check_bound(self.minimum, "minimum")
        _check_bound(self.maximum, "maximum")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(f"{self.name}: minimum exceeds maximum")

    @property
    def columns(self) -> tuple[str, ...]:
        """The metadata columns associated with this input."""
        return metadata_columns(self.name)

    def check_identity(self, row: abc.Mapping[str, str]) -> None:
        """Requires an exact match to the declared source, version and unit.

        Args:
            row: CSV cells keyed by header.

        Raises:
            ValueError: A required identity field is absent or differs.
        """
        for key in _METADATA[1:]:
            column = f"{self.name}__{key}"
            if row.get(column) != getattr(self, key):
                raise ValueError(f"{column} does not match the schema")

    def check_value(self, value: float, *, text: str | None = None) -> None:
        """Checks a parsed value against this feature's numeric domain.

        Args:
            value: Numeric input in the declared units.
            text: Original CSV number, when available. Check its digits if
                rounding to float64 could have hidden a domain violation.

        Raises:
            ValueError: Nonfinite input or a value outside the declared range.
        """
        if not math.isfinite(value):
            raise ValueError(f"{self.name}: expected a finite value")
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.name}: value below minimum {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{self.name}: value above maximum {self.maximum}")
        if text is None or value not in (self.minimum, self.maximum):
            return
        # A decimal just beyond a limit can round back onto it. Preserve
        # exact integer encodings of large binary64 values written by the
        # rolling feature writer, even if str(value) uses a shorter spelling.
        original = decimal.Decimal(text)
        if original == int(value):
            return
        boundary = decimal.Decimal(str(value))
        if value == self.minimum and original < boundary:
            raise ValueError(f"{self.name}: value below minimum {self.minimum}")
        if value == self.maximum and original > boundary:
            raise ValueError(f"{self.name}: value above maximum {self.maximum}")


@dataclasses.dataclass(frozen=True)
class FeatureSchema:
    """An immutable, ordered specification shared by training and prediction.

    Attributes:
        features: Nonempty tuple of distinct feature definitions.
    """

    features: tuple[Feature, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.features, tuple)
            or not self.features
            or not all(isinstance(item, Feature) for item in self.features)
        ):
            raise ValueError("Expected a nonempty tuple of feature definitions")
        if len(set(self.names)) != len(self.features):
            raise ValueError("Duplicate feature names in schema")

    @property
    def names(self) -> tuple[str, ...]:
        """The ordered columns expected by the estimator."""
        return tuple(item.name for item in self.features)

    @property
    def columns(self) -> tuple[str, ...]:
        """The required provenance columns for every selected feature."""
        return tuple(col for item in self.features for col in item.columns)


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    """Prevents a later JSON key from silently replacing an earlier one."""
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key in schema: {key}")
        result[key] = value
    return result


def load(path: str | os.PathLike[str]) -> FeatureSchema:
    """Reads a UTF-8 JSON document with a single features array.

    Args:
        path: JSON file with one object per feature in model input order.

    Returns:
        The validated, ordered schema.

    Raises:
        OSError: The file cannot be read.
        ValueError: Invalid JSON, ambiguous keys or invalid definitions.
    """
    with open(path, encoding="utf-8-sig") as source:
        document = json.load(
            source, object_pairs_hook=_unique, parse_float=_json_float
        )
    if (
        not isinstance(document, dict)
        or set(document) != {"features"}
        or not isinstance(document["features"], list)
    ):
        raise ValueError("Schema must contain only a features array")
    features = []
    for index, entry in enumerate(document["features"]):
        try:
            features.append(Feature(**entry))
        except TypeError as error:
            raise ValueError(
                f"features[{index}] requires name, source, version and unit "
                "with optional minimum and maximum"
            ) from error
        except ValueError as error:
            raise ValueError(f"features[{index}]: {error}") from error
    return FeatureSchema(tuple(features))
