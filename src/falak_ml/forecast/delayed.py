# SPDX-License-Identifier: SUL-1.0
"""Forecasts from saved, released prefixes when recent labels are pending."""

from collections import abc
import os

import pandas as pd

from falak_ml.forecast import _delayed_grid
from falak_ml.forecast import _delayed_io
from falak_ml.forecast import _horizon_features
from falak_ml.forecast import _origins
from falak_ml.forecast import _row_errors
from falak_ml.forecast import objects
from falak_ml.forecast import staggered
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _normalize, _series_ids
from falak_ml.forecast.regression import _Regression, regression


class DelayedPredictor:
    """Reusable pooled regression fitted at an explicit forecast date.

    Construct with fit_delayed or load. Each series may have a different
    number of pending labels. Only a contiguous released prefix is retained.
    """

    def __init__(self, state: _delayed_grid.State):
        self._state = state

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first date in this forecast, after any pending dates."""
        return self._state.grid.origin

    @property
    def horizon(self) -> int:
        """Returns the number of issued forecasts per ID."""
        return self._state.grid.horizon

    def releases(self) -> pd.DataFrame:
        """Reports the last included date and the remaining gap for each ID."""
        grid = self._state.grid
        result = grid.latest[["ds", "n_train"]].rename(
            columns={"ds": "train_end"}
        )
        return result.assign(bridge=grid.bridges).reset_index()

    def make_future_dataframe(self) -> pd.DataFrame:
        """Lists required feature dates, including recursive bridge steps."""
        keys = [
            member.make_future_dataframe()
            for member in self._state.members.values()
        ]
        return pd.concat(keys).sort_values(
            ["unique_id", "ds"], ignore_index=True
        )

    def get_missing_future(self, future: DataSource) -> pd.DataFrame:
        """Checks supplied IDs and dates and returns any missing future keys."""
        return self._state.grid.schema.keys(
            future, self.make_future_dataframe()
        )

    def predict(self, *, future: DataSource | None = None) -> pd.DataFrame:
        """Issues forecasts without refitting or exposing intermediate steps.

        Args:
            future: Target-date features on make_future_dataframe()'s grid.
                Required known_at timestamps must precede the issue date.
                Exclude y even for pending dates.

        Returns:
            One row per ID and lead, including the last released training
            date (train_end) and the number of unobserved periods (bridge).
        """
        # pylint: disable=protected-access
        state = self._state
        grid = state.grid
        latest = grid.latest
        if future is not None:
            future = read_data(future).reset_index(drop=True)
            future["unique_id"] = _series_ids(future)
            if set(future["unique_id"]) != set(grid.bridges.index):
                raise _row_errors.mismatch(
                    _normalize(future.assign(y=0.0), ()),
                    self.make_future_dataframe(),
                )
        parts = []
        for gap, member in state.members.items():
            subset = None
            if future is not None:
                subset = future[future["unique_id"].isin(member._ids)]
            parts.append(
                staggered._forecast(member, gap, subset, grid.origin, latest)
            )
        result = pd.concat(parts, ignore_index=True)
        result["model"] = "regression"
        return result.sort_values(["unique_id", "ds"], ignore_index=True)

    def update(
        self, data: DataSource, *, origin: str | pd.Timestamp
    ) -> "DelayedPredictor":
        """Refits in place on contiguous releases at a later forecast date.

        Supply new rows starting just after each updated ID's train_end,
        including earlier pending rows that have since arrived. A row for an
        earlier date is a correction, used from its own available_at on. IDs
        omitted from data keep their prior observations. An invalid update
        leaves the current fit intact. Returns self.
        """
        grid = self._state.grid
        revised = _delayed_grid.prepare(
            data, grid.recipe, origin=origin, previous=grid, **grid.options()
        )
        self._state = _delayed_grid.train(revised)
        return self

    def backtest(
        self,
        *,
        windows: int | None = None,
        step: int | None = None,
        cutoffs: _origins.Cutoffs | None = None,
        refit: bool | int = True,
    ) -> pd.DataFrame:
        """Replays historical forecasts on the retained observations only.

        Rolling windows end at each ID's released history. Pass cutoffs for
        explicit historical issue dates. Each fit respects the label releases
        at its own issue date, independent of the saved models.
        """
        grid = self._state.grid
        return staggered.backtest_staggered(
            grid.observations,
            grid.recipe,
            windows=windows,
            step=step,
            cutoffs=cutoffs,
            refit=refit,
            **grid.options(),
        )

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Saves fitted regressors and the released history for updates."""
        with objects.fallback(self, path, data_only):
            _delayed_io.save(path, self._state)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "DelayedPredictor":
        """Restores a saved fit without retraining or importing user classes."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(_delayed_io.load(path))


def fit_delayed(
    data: DataSource,
    model: _Regression | None = None,
    *,
    origin: str | pd.Timestamp,
    horizon: int = 1,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    known_by_horizon: _horizon_features.Selection | None = None,
) -> DelayedPredictor:
    """Fits pooled regression using only labels released before origin.

    Args:
        data: Contiguous observations with ds, y, available_at and optional
            unique_id. All observation dates must precede origin. Pending rows
            may be absent or have empty y. Within an ID, the first pending
            release blocks that row and every later row. A date may have
            several rows with different available_at. The newest one released
            before origin counts.
        model: A regression or lag_regression recipe. Defaults to scaled ridge.
        origin: Explicit first forecast date on the observation calendar.
        horizon: Number of forecasts per ID, excluding any pending steps.
        freq: Common pandas frequency for the observations and origin.
        known: Numeric target-date features with known_at timestamps.
        static: Numeric attributes constant within each ID.
        categorical: String or integer attributes constant within each ID.
        past: Numeric attributes released with y. Use direct or stacked
            regression when a forecast spans more than one step.
        sample_weight: Name of a nonnegative weight released with y.
        known_by_horizon: Subsets of known for direct or stacked forecasts,
            numbered from one at origin, regardless of each ID's delay.

    Returns:
        A predictor that can forecast repeatedly, save and update its fit.
    """
    grid = _delayed_grid.prepare(
        data,
        regression() if model is None else model,
        origin=origin,
        horizon=horizon,
        freq=freq,
        known=known,
        static=static,
        categorical=categorical,
        past=past,
        sample_weight=sample_weight,
        known_by_horizon=known_by_horizon,
    )
    return DelayedPredictor(_delayed_grid.train(grid))
