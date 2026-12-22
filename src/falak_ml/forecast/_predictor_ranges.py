# SPDX-License-Identifier: SUL-1.0
"""Ranges and quantiles of a predictor, and their scores."""

from collections import abc
from typing import Any

import pandas as pd

from falak_ml.forecast import _backup_model
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_panel as panel
from falak_ml.forecast import _transfer_intervals
from falak_ml.forecast import asymmetric
from falak_ml.forecast import distribution
from falak_ml.forecast.data import DataSource


class Ranges:
    """Adds calibrated uncertainty to point forecasts."""

    def transfer_intervals(
        self,
        history: DataSource,
        future: DataSource | None = None,
        *,
        model: str = "ensemble",
        method: str = "recalibrate",
        windows: int | None = None,
        step: int | None = None,
        score: str = "absolute",
        level: float = 0.8,
        lower_tail: float = 0.5,
        by: tuple[str, ...] = ("horizon",),
        scale: str = "mad",
        weights: abc.Mapping[Any, float] | pd.Series | None = None,
        estimator: str = "logistic",
        cv: int = 5,
        clip_quantile: float | None = 0.99,
    ) -> pd.DataFrame:
        """Returns intervals on new IDs without changing the current fit.

        By default replay ten target windows with the selected models.
        Use error_scaled for a target-to-source error ratio. Other methods
        work with source calibration errors alone. Choose scale_aligned,
        weighted_conformal or scale_aligned_weighted. Weighted methods take
        an explicit weight for each source and target ID or estimate them
        by cross-fitting on released history summaries.

        The score can be absolute, signed or distribution. The last two
        allow unequal tail probabilities. Each result includes lower and
        upper bounds, the error count, effective count and query mass.
        """
        return _transfer_intervals.predict(
            self._config,
            self._state,
            history,
            future,
            model=model,
            method=method,
            windows=windows,
            step=step,
            score=score,
            level=level,
            lower_tail=lower_tail,
            by=by,
            scale=scale,
            weights=weights,
            estimator=estimator,
            cv=cv,
            clip_quantile=clip_quantile,
        )

    @_backup_model.covered
    def predict_quantiles(
        self,
        future: DataSource | None = None,
        *,
        model: str = "ensemble",
        quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
        by: tuple[str, ...] | str = "scaled",
    ) -> pd.DataFrame:
        """Adds signed error quantiles from separate calibration windows.

        By default all series share their errors, in units of the size that
        is usual for each. Or group raw errors with by=("horizon",),
        ("unique_id",), both, or (). A group must have enough errors for
        each finite-sample rank.
        """
        points = self.predict(future, model=model)
        return calibration.quantiles(self._state, points, by, quantiles)

    @_backup_model.covered
    def predict_intervals(
        self,
        future: DataSource | None = None,
        *,
        model: str = "ensemble",
        level: float = 0.8,
        lower_tail: float = 0.5,
        by: tuple[str, ...] | str = "scaled",
    ) -> pd.DataFrame:
        """Calibrates lower and upper bounds separately from signed errors.

        lower_tail is the fraction of the miss budget below the interval.
        By default all series share their errors, in units of the size that
        is usual for each, and recent errors count most. Or group raw errors
        with by=("horizon",), ("unique_id",), both, or ().
        """
        points = self.predict(future, model=model)
        return calibration.intervals(self._state, points, by, level, lower_tail)

    def evaluate_quantiles(
        self,
        data: DataSource,
        *,
        quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
        by: tuple[str, ...] | str = "scaled",
    ) -> pd.DataFrame:
        """Scores each model's calibrated quantiles on one new horizon."""
        rows = calibration.quantiles(
            self._state, self._observed(data), by, quantiles
        )
        return distribution.distribution_scores(
            rows, by=calibration.reported(by)
        )

    def evaluate_intervals(
        self,
        data: DataSource,
        *,
        level: float = 0.8,
        lower_tail: float = 0.5,
        by: tuple[str, ...] | str = "scaled",
    ) -> pd.DataFrame:
        """Scores coverage, width and misses per model on one new horizon."""
        rows = calibration.intervals(
            self._state,
            self._observed(data),
            by,
            level,
            lower_tail,
        )
        return asymmetric.interval_diagnostics(
            rows,
            level=level,
            lower_tail=lower_tail,
            by=calibration.reported(by),
        )

    def _observed(self, data: DataSource) -> pd.DataFrame:
        """Joins actuals after all point forecasts are available."""
        return panel.observed(self._config, self._state, data)
