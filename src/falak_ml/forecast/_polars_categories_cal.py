# SPDX-License-Identifier: SUL-1.0
"""Retain categorical roles alongside a numeric interval forecaster."""

from __future__ import annotations

from collections import abc
import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

from falak_ml.forecast import objects
from falak_ml.forecast import (
    _polars_categories_io,
    polars_archive,
    polars_calibration_io,
    polars_horizon,
    polars_input,
)
from falak_ml.forecast._polars_categories import Schema
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_calibration import CalibratedPolars

if TYPE_CHECKING:
    import polars as pl

# Validate the saved vocabulary against the numeric predictor in each archive.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True, eq=False)
class CalibratedCategoricalPolars:
    """Numeric forecasts and intervals using fixed categorical indicators."""

    model: CalibratedPolars
    _schema: Schema

    @property
    def categories(self) -> dict[str, tuple[str, ...]]:
        """Return the labels known at the last fit in indicator order."""
        return dict(self._schema.entries)

    @property
    def errors(self) -> pl.DataFrame:
        """Return the released calibration errors used to compute bounds."""
        return self.model.errors

    @property
    def origins(self) -> pl.DataFrame:
        """Return the next issuance timestamp for each series."""
        return self.model.origins

    def make_future_dataframe(
        self,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Return the series and timestamps needed for future plans."""
        return self.model.make_future_dataframe(ids=ids, horizon=horizon)

    def get_missing_future(
        self,
        future: polars_input.Source,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Report absent keys for the requested series and leads."""
        return self.model.get_missing_future(future, ids=ids, horizon=horizon)

    def predict(
        self,
        future: polars_input.Source | None = None,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
        level: float | None = None,
        levels: abc.Sequence[float] | None = None,
    ) -> pl.DataFrame:
        """Encode the plan and return points, bounds and calibration counts."""
        if future is not None:
            future = self._schema.encode(future, self._schema.fields.known)
        return self.model.predict(
            future, ids=ids, horizon=horizon, level=level, levels=levels
        )

    def update(
        self, new_data: polars_input.Source
    ) -> CalibratedCategoricalPolars:
        """Advance series in place, preserving labels and interval errors."""
        encoded = self._schema.encode(new_data, self._schema.fields.extra)
        self.model.update(encoded)
        return self

    def _encode(self, history: polars_input.Source) -> pl.DataFrame:
        fields = self._schema.fields
        return self._schema.encode(history, fields.known + fields.extra)

    def recalibrate(
        self,
        new_data: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
    ) -> CalibratedCategoricalPolars:
        """Refresh interval evidence on a copy, keeping the same vocabulary."""
        fitted = self.model.recalibrate(
            self._encode(new_data), windows=windows, step=step
        )
        return dataclasses.replace(self, model=fitted)

    def transfer(
        self,
        history: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
        asymmetric: bool = True,
    ) -> CalibratedCategoricalPolars:
        """Recalibrate on new IDs using the source vocabulary and models."""
        fitted = self.model.transfer(
            self._encode(history),
            windows=windows,
            step=step,
            asymmetric=asymmetric,
        )
        return dataclasses.replace(self, model=fitted)

    @objects.writes
    def save(self, path: str | Path, *, data_only: bool = False) -> None:
        """Store labels, history, numeric parameters and interval evidence."""
        with objects.fallback(self, path, data_only):
            state = self.model._model._states[0]
            data = polars_calibration_io.describe_state(self.model)
            data["categorical"] = _polars_categories_io.describe_schema(
                self._schema
            )
            block, payload = polars_archive.pack(
                data, state.estimators, state._plan
            )
            _restore(block, payload)
            polars_archive.write(Path(path), block, payload)


def _restore(block: bytes, payload: bytes) -> CalibratedCategoricalPolars:
    data = polars_archive.decode(block)
    if not isinstance(data, dict):
        raise ValueError("Invalid categorical metadata")
    categories = data.pop("categorical")
    model = polars_calibration_io.restore_state(data, payload)
    schema = _polars_categories_io.restore_schema(
        categories, model._model._states[0]
    )
    return CalibratedCategoricalPolars(model, schema)


@objects.reads
def load(
    path: str | Path, *, trusted: bool = False, sha256: str | None = None
) -> CalibratedCategoricalPolars:
    """Read a checked categorical archive with calibration evidence."""
    if objects.stored(path):
        return objects.restored(path, CalibratedCategoricalPolars, trusted)
    engine = _library("polars")
    try:
        return _restore(*polars_archive.read(Path(path)))
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        ArithmeticError,
        RecursionError,
        engine.exceptions.PolarsError,
    ) as exc:
        raise ValueError(
            f"Invalid calibrated categorical Polars archive: {exc}"
        ) from exc
