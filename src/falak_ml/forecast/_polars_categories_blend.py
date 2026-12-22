# SPDX-License-Identifier: SUL-1.0
"""Deploy frozen blends that accept the original categorical labels."""

from __future__ import annotations

from collections import abc
import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

from falak_ml.forecast import objects
from falak_ml.forecast import (
    _polars_categories_io,
    _polars_ensemble,
    polars_archive,
    polars_callbacks,
    polars_horizon,
    polars_input,
)
from falak_ml.forecast._polars_categories import Schema
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

# Check the saved vocabulary against the numeric estimators in each archive.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True, eq=False)
class CategoricalEnsemble:
    """Frozen estimators, blend weights and one categorical vocabulary."""

    model: _polars_ensemble.PolarsEnsemble
    _schema: Schema

    @property
    def categories(self) -> dict[str, tuple[str, ...]]:
        """Return the labels known at the last fit in indicator order."""
        return dict(self._schema.entries)

    @property
    def origins(self) -> pl.DataFrame:
        """Return the first unobserved date per series."""
        return self.model.origins

    def make_future_dataframe(
        self,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Return exact future keys for each selected series."""
        return self.model.make_future_dataframe(ids=ids, horizon=horizon)

    def get_missing_future(
        self,
        future: polars_input.Source,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Find missing covariate keys across the selected calendars."""
        return self.model.get_missing_future(future, ids=ids, horizon=horizon)

    def predict(
        self,
        future: polars_input.Source | None = None,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
        level: float | None = None,
        levels: abc.Sequence[float] | None = None,
        before_predict: polars_callbacks.Callback | None = None,
        after_predict: polars_callbacks.Callback | None = None,
    ) -> pl.DataFrame:
        """Encode the plan and predict once per target with the final blend.

        Coverage levels and hooks follow the numeric ensemble. Hooks see
        indicator columns in place of the original labels.
        """
        if future is not None:
            future = self._schema.encode(future, self._schema.fields.known)
        return self.model.predict(
            future,
            ids=ids,
            horizon=horizon,
            level=level,
            levels=levels,
            before_predict=before_predict,
            after_predict=after_predict,
        )

    def update(self, new_data: polars_input.Source) -> CategoricalEnsemble:
        """Append observations in place, keeping labels and weights fixed."""
        self.model.update(
            self._schema.encode(new_data, self._schema.fields.extra)
        )
        return self

    def _encode(self, history: polars_input.Source) -> pl.DataFrame:
        fields = self._schema.fields
        return self._schema.encode(
            history,
            fields.known + fields.extra,
            planned=self.model._calibration is not None,
        )

    def recalibrate(
        self,
        new_data: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
    ) -> CategoricalEnsemble:
        """Refresh interval evidence on a copy, keeping the same vocabulary."""
        model = self.model.recalibrate(
            self._encode(new_data), windows=windows, step=step
        )
        return dataclasses.replace(self, model=model)

    def transfer(
        self,
        history: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
    ) -> CategoricalEnsemble:
        """Apply pooled weights and the fitted vocabulary to unseen series.

        New dynamic labels share the unseen indicator. A new static label
        requires a refit.
        """
        model = self.model.transfer(
            self._encode(history), windows=windows, step=step
        )
        return dataclasses.replace(self, model=model)

    @objects.writes
    def save(self, path: str | Path, *, data_only: bool = False) -> None:
        """Atomically save the ensemble with its plaintext labels."""
        with objects.fallback(self, path, data_only):
            block, payload = self.model.pack(
                categorical=_polars_categories_io.describe_schema(self._schema)
            )
            _restore(block, payload)
            polars_archive.write(Path(path), block, payload)


def _restore(
    block: bytes, payload: bytes
) -> _polars_ensemble.PolarsEnsemble | CategoricalEnsemble:
    """Attach the vocabulary only to archives that contain one."""
    data = polars_archive.decode(block)
    if not isinstance(data, dict) or "categorical" not in data:
        return _polars_ensemble.restore(data, payload)
    categories = data.pop("categorical")
    model = _polars_ensemble.restore(data, payload)
    schema = _polars_categories_io.restore_schema(
        categories, model._model._states[0]
    )
    return CategoricalEnsemble(model, schema)


@objects.reads
def load(
    path: str | Path, *, trusted: bool = False, sha256: str | None = None
) -> _polars_ensemble.PolarsEnsemble | CategoricalEnsemble:
    """Restore a saved Polars ensemble for prediction or further updates."""
    if objects.stored(path):
        return objects.restored(
            path, _polars_ensemble.PolarsEnsemble | CategoricalEnsemble, trusted
        )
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
        raise ValueError(f"Invalid Polars ensemble archive: {exc}") from exc
