# SPDX-License-Identifier: SUL-1.0
"""Polars regressions with categorical inputs learned at each fit."""

from __future__ import annotations
import os

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING

import numpy as np

from falak_ml.forecast import objects
from falak_ml.forecast import (
    _polars_starts,
    _polars_categories_cal,
    _polars_categories_io,
    _validation,
    polars_calibration,
    polars_callbacks,
    polars_horizon,
    polars_input,
    polars_options,
    polars_scores,
)
from falak_ml.forecast._polars_categories import Folds, Schema
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_cv import (
    PolarsBacktest,
    rolling_predictions,
)
from falak_ml.forecast.polars_fitted import PolarsFitted
from falak_ml.forecast.polars_fit import fit_polars

if TYPE_CHECKING:
    import polars as pl


@dataclasses.dataclass(frozen=True, eq=False)
class CategoricalPolars:
    """Polars estimator state and a fixed categorical input schema."""

    model: PolarsFitted
    _schema: Schema

    @property
    def categories(self) -> dict[str, tuple[str, ...]]:
        """Return the learned labels in indicator order."""
        return dict(self._schema.entries)

    def predict(
        self,
        future: polars_input.Source | None = None,
        *,
        horizon: polars_horizon.Horizon = None,
        before_predict: polars_callbacks.Callback | None = None,
        after_predict: polars_callbacks.Callback | None = None,
    ) -> pl.DataFrame:
        """Encode a future plan and predict the requested leads."""
        if future is not None:
            future = self._schema.encode(future, self._schema.fields.known)
        return self.model.predict(
            future,
            horizon=horizon,
            before_predict=before_predict,
            after_predict=after_predict,
        )

    def make_future_dataframe(
        self, *, horizon: polars_horizon.Horizon = None
    ) -> pl.DataFrame:
        """Return the series and timestamp keys for future plans."""
        return self.model.make_future_dataframe(horizon=horizon)

    def fitted_values(
        self,
        *,
        horizon: polars_horizon.Horizon = None,
        levels: abc.Sequence[float] | None = None,
    ) -> pl.DataFrame:
        """Return retained training predictions and optional Gaussian bands."""
        return self.model.fitted_values(horizon=horizon, levels=levels)

    def update(self, new_data: polars_input.Source) -> CategoricalPolars:
        """Advance the forecast state in place without relearning categories."""
        self.model.update(
            self._schema.encode(new_data, self._schema.fields.extra)
        )
        return self

    def transfer(self, history: polars_input.Source) -> CategoricalPolars:
        """Reuse this vocabulary and prediction weights on new IDs."""
        encoded = self._schema.encode(history, self._schema.fields.extra)
        return CategoricalPolars(self.model.transfer(encoded), self._schema)

    def replace_history(
        self, history: polars_input.Source
    ) -> CategoricalPolars:
        """Rebuild the current series from corrected observations."""
        encoded = self._schema.encode(history, self._schema.fields.extra)
        return CategoricalPolars(
            self.model.replace_history(encoded), self._schema
        )

    def subset(
        self, ids: abc.Sequence[str | int] | pl.Series
    ) -> CategoricalPolars:
        """Reuse the fitted vocabulary on a subset of series."""
        return CategoricalPolars(self.model.subset(ids), self._schema)

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Save supported numeric estimators, history and plaintext labels."""
        with objects.fallback(self, path, data_only):
            _polars_categories_io.save(self.model, self._schema, path)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> CategoricalPolars:
        """Restore a categorical archive from trusted storage."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(*_polars_categories_io.load(path))

    @staticmethod
    def calibrate(
        data: polars_input.Source,
        models: polars_options.Models | None = None,
        *,
        horizon: int | abc.Sequence[int],
        categorical: abc.Sequence[str],
        windows: int,
        step: int | None = None,
        refit: bool | int = True,
        max_categories: int = 64,
        level: float = 0.9,
        asymmetric: bool = False,
        calibration_window: int | None = None,
        keep_last_n: int | None = None,
        **options: Any,
    ) -> _polars_categories_cal.CalibratedCategoricalPolars:
        """Calibrate numeric forecasts with categorical inputs.

        Learn the vocabulary at each refit using only published training
        rows. Use disjoint forecast windows for interval errors. By default,
        deploy a final fit on all available data. With refit=False, reuse
        the first window's model and vocabulary through deployment.
        """
        if level is None:
            raise ValueError("A calibration level is required")
        polars_scores.validate(level, calibration_window, asymmetric)
        folds = Folds(
            data, models, horizon, categorical, max_categories, None, options
        )
        if (
            step is not None
            and _validation.positive(step, "step") < folds.horizon
        ):
            raise ValueError(
                "step must be at least the maximum calibration lead"
            )
        backtest, last = rolling_predictions(
            folds, windows, step, refit, None, None
        )
        late = _polars_starts.late(folds.panel)
        previous = last if refit is False else None
        final = folds.at(folds.panel.count, previous, partial=bool(late))
        _polars_starts.announce(late, final)
        assert folds.schema is not None
        if keep_last_n is not None:
            final = dataclasses.replace(final, _keep_last_n=keep_last_n)
        # pylint: disable-next=protected-access
        model = polars_calibration._calibrated(
            backtest,
            final,
            windows,
            step,
            level,
            calibration_window,
            asymmetric,
        )
        return _polars_categories_cal.CalibratedCategoricalPolars(
            model, folds.schema
        )

    @staticmethod
    @objects.reads
    def load_calibrated(
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> _polars_categories_cal.CalibratedCategoricalPolars:
        """Restore a calibrated categorical archive from trusted storage."""
        return _polars_categories_cal.load(path, trusted=trusted)


def fit_categorical_polars(
    data: polars_input.Source,
    models: polars_options.Models | None = None,
    *,
    horizon: int | abc.Sequence[int],
    categorical: abc.Sequence[str],
    max_categories: int = 64,
    **options: Any,
) -> CategoricalPolars:
    """Fit Polars regressions with fixed one-hot columns for selected fields.

    Args:
        data: Polars or pandas panel, lazy input, CSV or Parquet path.
        models: Named regression estimators. Defaults to ridge.
        horizon: Maximum lead or sparse increasing leads.
        categorical: Fields in known, past or static that hold strings,
            integers or true and false.
        max_categories: Allowed distinct published labels per field.
        **options: Additional fit_polars arguments, including covariate roles.

    Returns:
        A predictor accepting raw categories. New dynamic labels share an
        unseen indicator. New static categories require a refit.
    """
    folds = Folds(
        data, models, horizon, categorical, max_categories, 0, options
    )
    schema, arguments = folds.arguments(folds.panel.count)
    return CategoricalPolars(fit_polars(**arguments), schema)


def categorical_polars_cv(
    data: polars_input.Source,
    models: polars_options.Models | None = None,
    *,
    horizon: int | abc.Sequence[int],
    categorical: abc.Sequence[str],
    windows: int,
    step: int | None = None,
    gap: int = 0,
    refit: bool | int = True,
    max_categories: int = 64,
    before_predict: polars_callbacks.Callback | None = None,
    after_predict: polars_callbacks.Callback | None = None,
    level: float | None = None,
    levels: abc.Sequence[float] | None = None,
    asymmetric: bool = False,
    calibration_window: int | None = None,
    include_reference: bool = False,
    fitted: bool = False,
    **options: Any,
) -> pl.DataFrame | PolarsBacktest:
    """Evaluate categorical models with a fresh vocabulary at every refit.

    Timing, callbacks, lead selection, interval calibration and diagnostics
    follow polars_cv. Additional options are passed to the Polars design.
    Pass levels instead of level for one row per requested coverage target
    in the given order.
    """
    if not isinstance(include_reference, bool) or not isinstance(fitted, bool):
        raise ValueError("include_reference and fitted must be boolean")
    if (
        not isinstance(gap, (int, np.integer))
        or isinstance(gap, (bool, np.timedelta64))
        or gap < 0
    ):
        raise ValueError("gap must be a nonnegative integer")
    gap = int(gap)
    coverage = polars_scores.validate(
        level, calibration_window, asymmetric, levels
    )
    folds = Folds(
        data, models, horizon, categorical, max_categories, gap, options
    )
    diagnostics = [] if fitted else None
    frame, _ = rolling_predictions(
        folds,
        windows,
        step,
        refit,
        before_predict,
        after_predict,
        gap,
        include_reference=include_reference,
        diagnostics=diagnostics,
    )
    if coverage is not None:
        frame, _ = polars_scores.intervals(
            frame, frame.head(0), coverage, calibration_window, asymmetric
        )
    if diagnostics is not None:
        return PolarsBacktest(frame, _library("polars").concat(diagnostics))
    return frame
