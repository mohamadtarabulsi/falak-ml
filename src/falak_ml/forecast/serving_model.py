# SPDX-License-Identifier: SUL-1.0
"""Validation shared by batch and local regression scoring."""

import json
from typing import Any

import pandas as pd

from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast._transformed_regression import (
    TransformedRegression,
)
from falak_ml.forecast.fitted import FittedRegression

_MAX_STEPS = 1024
_MAX_ROWS = 10_000


class LimitExceeded(ValueError):
    """The requested forecast is too large to serve over HTTP."""


def _distinct(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return values


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number {value}")


class Scorer:
    """Scores one fixed forecast origin without exposing the training target."""

    def __init__(self, fitted: FittedRegression | TransformedRegression):
        self._fitted = fitted
        # Read the archive's shape before allocating a potentially large grid.
        # pylint: disable=protected-access
        inner = (
            fitted._inner
            if isinstance(fitted, TransformedRegression)
            else fitted
        )
        self._features = input_scales.supplied(inner._schema).known
        self._default = inner._leads[-1]
        self._ids = inner._ids
        # pylint: enable=protected-access
        extra = (*self._features, "known_at") if self._features else ()
        self._columns = ("unique_id", "ds", *extra)

    def template(self, horizon: int | None) -> pd.DataFrame:
        """Builds a CSV template with the exact keys for this forecast."""
        return self._fitted.make_future_dataframe(horizon).reindex(
            columns=self._columns
        )

    def predict(
        self, horizon: int | None, future: pd.DataFrame | None
    ) -> pd.DataFrame:
        """Scores a future grid and omits historical values."""
        if future is not None and set(future) != set(self._columns):
            raise ValueError("Expected columns " + ", ".join(self._columns))
        return self._fitted.predict(horizon, future=future).drop(
            columns="reference"
        )

    def _records(self, rows: object) -> pd.DataFrame:
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected nonempty list of future rows")
        if len(rows) > _MAX_ROWS:
            raise LimitExceeded("Too many rows")
        columns = set(self._columns)
        for row in rows:
            if not isinstance(row, dict) or row.keys() != columns:
                raise ValueError("Unexpected fields in future row")
            if not isinstance(row["unique_id"], str):
                raise ValueError("Expected a string ID")
            if not isinstance(row["ds"], str) or (
                self._features and not isinstance(row["known_at"], str)
            ):
                raise ValueError("Expected timestamp strings")
            for feature in self._features:
                value = row[feature]
                if isinstance(value, bool) or not isinstance(
                    value, (int, float)
                ):
                    raise ValueError("Expected numeric features")
        return pd.DataFrame(rows, dtype=object)

    def score_json(self, data: bytes) -> dict[str, Any]:
        """Validates and scores a bounded JSON request for the local server."""
        body = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_distinct,
            parse_constant=_reject_constant,
        )
        if not isinstance(body, dict) or body.keys() - {"horizon", "future"}:
            raise ValueError("Unexpected request fields")
        steps = body.get("horizon", self._default)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("Expected a positive horizon")
        if steps > _MAX_STEPS or len(self._ids) * steps > _MAX_ROWS:
            raise LimitExceeded("Too many steps or series")
        # A long identifier would otherwise be repeated once per lead.
        if any(len(key) > 256 for key in self._ids):
            raise LimitExceeded("ID exceeds 256 characters")
        future = self._records(body["future"]) if "future" in body else None
        result = self.predict(steps, future)
        for name in ("ds", "origin"):
            result[name] = [stamp.isoformat() for stamp in result[name]]
        return {"predictions": result.to_dict("records")}
