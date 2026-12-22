# SPDX-License-Identifier: SUL-1.0
"""Train pooled regressors on release-aware groups that can vary by date."""

from collections import abc
import copy
import dataclasses
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base, linear_model, pipeline, preprocessing

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _grouped_design as design
from falak_ml.forecast import _grouped_archive, _row_errors, _validation
from falak_ml.forecast import objects
from falak_ml.forecast._grouped_design import LagGroup
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import (
    _calendar,
    _series_ids,
    _timestamps,
    planned,
)
from falak_ml.forecast.regression import _checked

_KEYS = ["unique_id", "ds"]


def _template(estimator):
    if estimator is None:
        return pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge()
        )
    return base.clone(estimator)


def _with_static(history, data, config):
    """Carry static labels forward unless explicitly provided."""
    raw = read_data(data).reset_index(drop=True)
    if not raw.columns.is_unique or "ds" not in raw:
        raise ValueError("Expected distinct columns including ds")
    raw = raw.assign(unique_id=_series_ids(raw), ds=_timestamps(raw["ds"]))
    if config.static:
        labels = history.drop_duplicates("unique_id").set_index("unique_id")
        for key in config.static:
            if key not in raw:
                raw[key] = raw.unique_id.map(labels[key])
    return raw.sort_values(_KEYS, ignore_index=True)


@dataclasses.dataclass
class FittedGroupedRegression:
    """Pooled model with immutable weights and replaceable panel history.

    Attributes:
        horizon: Default forecast length.
        strategy: Separate direct regressions or one recursive regression.
        origin: First date eligible for forecasting.
        feature_names: Ordered estimator inputs keyed by fitted lead.
        training_rows: Number of usable training examples by fitted lead.
    """

    horizon: int
    strategy: str
    origin: pd.Timestamp
    feature_names: dict[int, tuple[str, ...]]
    training_rows: dict[int, int]
    _config: design.Config = dataclasses.field(repr=False)
    _history: pd.DataFrame = dataclasses.field(repr=False)
    _models: dict[int, Any] = dataclasses.field(repr=False)
    _trained_at: pd.Timestamp = dataclasses.field(repr=False)

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Write a data-only archive including the current panel and weights."""
        with objects.fallback(self, path, data_only):
            _grouped_archive.save(path, self)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "FittedGroupedRegression":
        """Read a saved grouped model after verifying its feature designs."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(**_grouped_archive.load(path))

    def _length(self, horizon):
        steps = (
            self.horizon
            if horizon is None
            else _validation.positive(horizon, "horizon")
        )
        if self.strategy == "direct" and steps > self.horizon:
            raise ValueError("Cannot extend a direct model past its horizon")
        return steps

    def make_future_dataframe(self, horizon: int | None = None) -> pd.DataFrame:
        """Build the required grid for future covariates and partition keys."""
        grid = pd.MultiIndex.from_product(
            [
                self._history.unique_id.unique(),
                _calendar(
                    self.origin, self._length(horizon), self._config.freq
                ),
            ],
            names=_KEYS,
        )
        return grid.to_frame(index=False)

    def _forecast_rows(self, horizon, future):
        expected = self.make_future_dataframe(horizon)
        raw = _with_static(
            self._history, expected if future is None else future, self._config
        )
        supplied = raw
        raw = raw[~_row_errors.later(raw, expected)].reset_index(drop=True)
        if not raw[_KEYS].equals(expected):
            raise _row_errors.mismatch(supplied, expected)
        if "y" in raw and raw.y.notna().any():
            raise ValueError("Future labels must be blank")
        if self._config.inputs:
            raw = planned(raw)
            missing = set(self._config.inputs).difference(raw.columns)
            if missing:
                raise ValueError(
                    f"Future rows need the inputs {sorted(missing)}. Pass "
                    "future with one column for each"
                )
            raw["known_at"] = _timestamps(raw["known_at"])
            late = raw.known_at >= self.origin
            if late.any():
                raise _row_errors.late(raw[late], self.origin)
        raw["y"] = np.nan
        raw["available_at"] = pd.Series(
            pd.NaT, index=raw.index, dtype="datetime64[ns]"
        )
        rows = pd.concat(
            [self._history, raw[self._history.columns]], ignore_index=True
        )
        rows, _ = self._config.normalize(rows)
        # Simulated steps must never reveal a late actual or a late key.
        for key in ("available_at", "known_at"):
            if key in rows:
                rows.loc[rows[key] >= self.origin, key] = pd.Timestamp.max
        return rows

    def predict(
        self, horizon: int | None = None, *, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Forecast all IDs, requiring future inputs before the first issue."""
        steps = self._length(horizon)
        rows = self._forecast_rows(steps, future)
        rows = self._config.recent(rows, self.origin)
        dates = rows.loc[rows.y.isna(), "ds"].unique()
        output = rows.loc[rows.y.isna(), _KEYS].copy()
        output["origin"] = self.origin
        output["horizon"] = output.groupby("unique_id").cumcount() + 1
        published = self._history.loc[self._history.available_at < self.origin]
        output["reference"] = output.unique_id.map(
            published.groupby("unique_id").y.last()
        )
        output["model"] = "grouped_regression"
        output["prediction"] = np.nan
        batch = design.Design(rows, self._config)
        for lead, date in enumerate(dates, 1):
            step = 1 if self.strategy == "recursive" else lead
            matrix, usable = batch.features(step)
            mask = rows.ds == date
            if not usable[mask].all():
                raise ValueError(
                    f"Unavailable grouped feature at horizon {lead}"
                )
            block = matrix.loc[mask].to_numpy()
            values = _checked(self._models[step], block)
            output.loc[output.ds == date, "prediction"] = values
            if self.strategy == "recursive" and lead < steps:
                rows.loc[mask, "y"] = values
                rows.loc[mask, "available_at"] = date
                batch = design.Design(rows, self._config)
        return output.reset_index(drop=True)

    def update(self, new_data: DataSource) -> "FittedGroupedRegression":
        """Append synchronized observations in place without retraining."""
        extra = _with_static(self._history, new_data, self._config)
        fresh, _ = self._config.normalize(extra)
        if fresh.ds.min() != self.origin or not np.array_equal(
            fresh.unique_id.unique(), self._history.unique_id.unique()
        ):
            raise ValueError(
                "Expected all fitted IDs starting at the next date"
            )
        combined = pd.concat([self._history, fresh], ignore_index=True)
        rows, origin = self._config.history(combined)
        self._history, self.origin = rows, origin
        return self

    def transfer(self, history: DataSource) -> "FittedGroupedRegression":
        """Return a new model using these weights on a replacement panel."""
        rows, origin = self._config.history(history)
        if origin < self._trained_at:
            raise ValueError("Transferred history precedes the training cutoff")
        return dataclasses.replace(self, _history=rows, origin=origin)


def fit_grouped_regression(
    data: DataSource,
    *,
    groups: abc.Sequence[LagGroup],
    horizon: int = 1,
    strategy: str = "direct",
    estimator: Any = None,
    known: abc.Sequence[str] = (),
    freq: str = "D",
    missing: str = "raise",
) -> FittedGroupedRegression:
    """Learn a pooled model with arbitrary combinations of grouping scopes.

    Args:
        data: Complete regular panel ending immediately before the origin.
            Series may start on different dates.
        groups: One or more groups of lag expressions.
        horizon: Number of leads to fit, or default recursive length.
        strategy: Use "direct" or "recursive".
        estimator: Cloneable regressor. Defaults to standardized ridge.
        known: Numeric target-date features. Their publication timestamp
            must cover all dynamic partition labels too.
        freq: Pandas frequency for the common calendar.
        missing: "raise" skips incomplete training examples and rejects
            incomplete predictions. "indicator" adds a binary flag per
            feature and fills missing values with zero.

    Returns:
        A fitted model with one estimator per direct lead or one recursive
        estimator. All fits exclude outcomes unreleased at the fit origin.
    """
    horizon = _validation.positive(horizon, "horizon")
    if strategy not in ("direct", "recursive"):
        raise ValueError("strategy must be 'direct' or 'recursive'")
    config = copy.deepcopy(design.Config(groups, known, freq, missing))
    rows, origin = config.history(data)
    batch = design.Design(rows, config)
    models, names, sizes = {}, {}, {}
    for lead in range(1, (horizon if strategy == "direct" else 1) + 1):
        matrix, eligible = batch.features(lead)
        eligible &= rows.available_at < origin
        if not eligible.any():
            raise ValueError(f"No released training examples for lead {lead}")
        model = _template(estimator)
        errors.call(
            "fit",
            model.fit,
            matrix.loc[eligible].to_numpy(),
            rows.loc[eligible, "y"].to_numpy(),
        )
        models[lead] = model
        names[lead] = tuple(matrix)
        sizes[lead] = int(eligible.sum())
    return FittedGroupedRegression(
        horizon, strategy, origin, names, sizes, config, rows, models, origin
    )


def grouped_backtest(
    data: DataSource,
    *,
    groups: abc.Sequence[LagGroup],
    horizon: int,
    windows: int,
    step: int | None = None,
    strategy: str = "direct",
    estimator: Any = None,
    known: abc.Sequence[str] = (),
    freq: str = "D",
    missing: str = "raise",
) -> pd.DataFrame:
    """Refit at successive origins and retain forecasts and realized outcomes.

    Uses the fit options of fit_grouped_regression. The latest of the
    requested windows ends at the final observation. The step between
    origins defaults to horizon. Results include labels still pending at
    their respective origins for subsequent evaluation with scores().
    """
    horizon = _validation.positive(horizon, "horizon")
    windows = _validation.positive(windows, "windows")
    gap = horizon if step is None else _validation.positive(step, "step")
    rows, _ = design.Config(groups, known, freq, missing).history(data)
    dates = np.sort(rows.ds.unique())
    start = len(dates) - horizon - gap * (windows - 1)
    if start < 1:
        raise ValueError("Not enough history for requested windows")
    forecasts = []
    for offset in range(start, len(dates) - horizon + 1, gap):
        past = rows[rows.ds < dates[offset]]
        fitted = fit_grouped_regression(
            past,
            groups=groups,
            horizon=horizon,
            strategy=strategy,
            estimator=estimator,
            known=known,
            freq=freq,
            missing=missing,
        )
        test = rows[rows.ds.between(dates[offset], dates[offset + horizon - 1])]
        # A series without a past has nothing to forecast from yet.
        test = test[test.unique_id.isin(past.unique_id)]
        predicted = fitted.predict(
            future=test.drop(columns=["y", "available_at"])
        )
        forecasts.append(
            predicted.assign(
                actual=test.y.to_numpy(),
                available_at=test.available_at.to_numpy(),
            )
        )
    return pd.concat(forecasts, ignore_index=True)
