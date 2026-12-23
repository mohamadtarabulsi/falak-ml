# SPDX-License-Identifier: SUL-1.0
"""Compares and deploys models for panels with different final dates."""

# A staggered predictor owns private copies of each Predictor state.
# pylint: disable=protected-access

from collections import abc
import copy
import os
from typing import Any

import pandas as pd

from falak_ml.forecast import _input_cells
from falak_ml.forecast import _budget
from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast.checkpoints import Checkpoint
from falak_ml.forecast import objects
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _predictor_validation as splits
from falak_ml.forecast import _ragged, _row_errors, _short_series
from falak_ml.forecast import _staggered_archive
from falak_ml.forecast._predictor_local import needs_panel
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import (
    _normalize,
    _series_ids,
    _timestamps,
    planned,
)
from falak_ml.forecast.predictor import Predictor
from falak_ml.forecast import staggered_quantiles


def _panels(data, config, pool):
    """Selects complete, released prefixes at each group's issue date.

    Yields the target IDs, their rows with those of longer series, and how
    many groups are left, including this one.
    """
    frame, _ = _ragged.checked_history(
        data,
        config.freq,
        config.known,
        config.static,
        config.categorical,
        config.past,
        sample_weight=config.sample_weight,
    )
    ends = frame.groupby("unique_id", sort=False).tail(1)
    starts = frame.groupby("unique_id", sort=False)["origin"].transform("max")
    _calendar_errors.released(frame, starts)
    dates = ends.groupby("origin", sort=True)
    for done, (origin, rows) in enumerate(dates):
        targets = tuple(rows["unique_id"])
        ready = frame["origin"].eq(origin) & frame["released_at"].lt(origin)
        if pool:
            ready &= frame["n_train"].ge(rows["n_train"].min())
        else:
            ready &= frame["unique_id"].isin(targets)
        ids = frame.loc[ready, "unique_id"]
        history = frame.loc[
            frame["origin"].le(origin) & frame["unique_id"].isin(ids)
        ]
        if config.known:
            late = history.loc[history["known_at"].ge(origin), "unique_id"]
            if late.isin(targets).any():
                raise ValueError("Expected known_at before each ID's origin")
            history = history.loc[~history["unique_id"].isin(late)]
        columns = ["origin", "n_train", "released_at"]
        yield targets, history.drop(columns=columns), dates.ngroups - done


def _share(budget: _budget.Budget, left: int) -> float | None:
    """Splits the seconds that remain evenly over the fits that are left."""
    if budget.time_limit is None:
        return None
    # Without any time left, a fit still validates one model.
    return max(budget.time_limit - budget.elapsed, 1e-9) / left


def _active(predictor, ids):
    """Keeps donor evidence for calibration but only forecasts requested IDs."""
    if needs_panel(predictor._state.members):
        return predictor
    selected = copy.copy(predictor)
    selected._fit = predictor._state.subset(ids)
    return selected


def _select(frame, ids):
    """Returns only target rows from a possibly joint forecast."""
    return frame.loc[frame["unique_id"].isin(ids)].reset_index(drop=True)


def _joint_inputs(predictor, groups, ids, source):
    """Builds donor plans from dated inputs, never from future target values."""
    grid = predictor.make_future_dataframe()
    donors = set(grid["unique_id"]).difference(ids)
    if not donors:
        return _select(source, ids)
    if "ds" not in source:
        raise ValueError("Expected future dates in ds")
    rows = source.loc[source["unique_id"].isin(donors.union(ids))].copy()
    rows["ds"] = _timestamps(rows["ds"])
    keys = ["unique_id", "ds"]
    columns = keys.copy()
    if predictor._config.known:
        columns.extend([*predictor._config.known, "known_at"])
        rows = planned(_input_cells.derive(rows, predictor._config.known))
        rows["known_at"] = _timestamps(rows["known_at"])
    # A peer's first requested date can fall inside its own saved history.
    # The full forecast validates these plans at the earlier issue time.
    parts = [rows.loc[rows["unique_id"].isin(donors)]]
    for targets, peer in groups.items():
        common = donors.intersection(targets)
        if common:
            parts.append(_select(peer._state.history[columns], common))
    plans = _select(grid, donors).merge(
        pd.concat(parts, ignore_index=True), on=keys
    )
    return pd.concat([_select(rows, ids), plans], ignore_index=True)


class StaggeredPredictor:
    """Trains a separate predictor at every distinct final forecast origin.

    Each series receives forecasts from its own origin. A series observed
    further into the future can contribute earlier, fully released rows to
    other groups without providing its later outcomes.
    """

    def __init__(self, predictor: Predictor, *, pool: bool = True):
        """Copies a predictor's settings and discards its fitted state.

        Args:
            predictor: Template for selection, feature roles and horizon.
            pool: Include released prefixes from longer series at each
                origin. Donor histories must be at least as long as the
                shortest target history at that origin. Set False to train
                only on IDs with the same final date.
        """
        if not isinstance(predictor, Predictor):
            raise TypeError("Expected a Predictor template")
        if not isinstance(pool, bool):
            raise TypeError("Expected a boolean pool setting")
        _short_series.reject(predictor, "StaggeredPredictor")
        self._template = copy.copy(predictor)
        self._template._fit = None
        self._pool = pool
        self._groups: dict[tuple[str, ...], Predictor] = {}

    def fit(
        self,
        data: DataSource,
        models: abc.Mapping[str, fitting.Recipe] | None = None,
        *,
        preset: str | None = None,
        pretrained: bool = False,
        exclude: abc.Sequence[str] = (),
        on_error: str = "raise",
        validation_refit: presets.Refit = "preset",
        windows: splits.Windows = None,
        step: int | None = None,
        calibration_windows: int = 0,
        ensemble_size: int = 10,
        time_limit: float | None = None,
        patience: int | None = None,
    ) -> "StaggeredPredictor":
        """Validates candidates, calibrates and refits at each distinct origin.

        Predictor.fit arguments apply separately to each group. The groups
        share time_limit, and time that one leaves over goes to the next.
        Existing forecasts remain available if any group fails to fit.
        """
        groups = {}
        budget = _budget.Budget(time_limit, None, [])
        budget.start()
        panels = _panels(data, self._template._config, self._pool)
        for ids, history, left in panels:
            groups[ids] = copy.copy(self._template).fit(
                history,
                models,
                windows=windows,
                preset=preset,
                pretrained=pretrained,
                exclude=exclude,
                on_error=on_error,
                validation_refit=validation_refit,
                step=step,
                calibration_windows=calibration_windows,
                ensemble_size=ensemble_size,
                time_limit=_share(budget, left),
                patience=patience,
            )
        self._groups = groups
        return self

    def fit_single(
        self,
        data: DataSource,
        model: fitting.Recipe,
        *,
        name: str = "model",
        calibration_windows: int = 0,
    ) -> "StaggeredPredictor":
        """Fits the chosen model at each issue date without a ranking."""
        groups = {}
        panels = _panels(data, self._template._config, self._pool)
        for ids, history, _ in panels:
            groups[ids] = copy.copy(self._template).fit_single(
                history,
                model,
                name=name,
                calibration_windows=calibration_windows,
            )
        self._groups = groups
        return self

    def fit_quantiles(
        self,
        data: DataSource,
        models: Forecasters | None = None,
        **options: Any,
    ) -> staggered_quantiles.StaggeredQuantiles:
        """Finds a model of ranges for each distinct final date.

        Automatic windows need more rows than the forecast has steps. Series
        with fewer get the model in prefer, a pretrained one from the preset
        or their last value, without a test and with a warning.

        Args:
            data: Rows of series that may end on different dates, with future
                known inputs as needed.
            models: Named recipes, as in Predictor.fit_quantiles.
            **options: Other arguments of Predictor.fit_quantiles, such as
                preset, quantiles and windows. They apply to each search.

        Returns:
            A separate result with its own forecasts. Models fitted earlier
            don't change.
        """
        config = self._template._config
        searches = {}
        for ids, rows in staggered_quantiles.panels(
            data, config, pool=self._pool
        ):
            searches.update(
                staggered_quantiles.compare(
                    self._template, ids, rows, models, options
                )
            )
        return staggered_quantiles.StaggeredQuantiles(
            searches, config, self._pool
        )

    @property
    def _fitted(self):
        if not self._groups:
            raise ValueError("Call fit before using the predictor")
        return self._groups

    def _report(self, method):
        return pd.concat(
            [
                method(predictor).assign(
                    issue_at=predictor.origin,
                    n_targets=len(ids),
                    n_series=predictor._state.history["unique_id"].nunique(),
                )
                for ids, predictor in self._fitted.items()
            ],
            ignore_index=True,
        )

    def failed_models(self) -> pd.DataFrame:
        """Lists skipped candidates by issue date."""
        return self._report(Predictor.failed_models)

    def fit_summary(self) -> pd.DataFrame:
        """Reports fitted members, weights and timings by issue date."""
        return self._report(Predictor.fit_summary)

    def leaderboard(self, *, brief: bool = False) -> pd.DataFrame:
        """Ranks candidates within each group, including any donor series."""
        return self._report(
            lambda predictor: predictor.leaderboard(brief=brief)
        )

    def validation_predictions(self) -> pd.DataFrame:
        """Returns the rolling forecasts used for selection at each date."""
        return self._report(Predictor.validation_predictions)

    def make_future_dataframe(self) -> pd.DataFrame:
        """Lists the exact ID and date pairs needed for prediction."""
        return pd.concat(
            [
                _select(predictor.make_future_dataframe(), ids)
                for ids, predictor in self._fitted.items()
            ],
            ignore_index=True,
        )

    def _forecast(self, future, method, **kwargs):
        groups = self._fitted
        source = None
        if future is not None:
            source = read_data(future)
            source = source.assign(unique_id=_series_ids(source))
            expected = {key for ids in groups for key in ids}
            if set(source["unique_id"]) != expected:
                raise _row_errors.mismatch(
                    _normalize(source.assign(y=0.0), ()),
                    self.make_future_dataframe(),
                )
        parts = []
        for ids, predictor in groups.items():
            active = _active(predictor, ids)
            rows = None
            if source is not None:
                if active is predictor:
                    rows = _joint_inputs(predictor, groups, ids, source)
                else:
                    rows = _select(source, ids)
            parts.append(_select(method(active, rows, **kwargs), ids))
        return pd.concat(parts, ignore_index=True)

    def predict(
        self,
        future: DataSource | None = None,
        *,
        model: str = "ensemble",
    ) -> pd.DataFrame:
        """Predicts once per target and lead using the local blend or member."""
        return self._forecast(future, Predictor.predict, model=model)

    def predict_quantiles(
        self,
        future: DataSource | None = None,
        *,
        model: str = "ensemble",
        quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
        by: tuple[str, ...] = ("horizon",),
    ) -> pd.DataFrame:
        """Calibrates quantiles with errors available at each issue date."""
        return self._forecast(
            future,
            Predictor.predict_quantiles,
            model=model,
            quantiles=quantiles,
            by=by,
        )

    def predict_intervals(
        self,
        future: DataSource | None = None,
        *,
        model: str = "ensemble",
        level: float = 0.8,
        lower_tail: float = 0.5,
        by: tuple[str, ...] = ("horizon",),
    ) -> pd.DataFrame:
        """Calibrates asymmetric bounds separately at each issue date."""
        return self._forecast(
            future,
            Predictor.predict_intervals,
            model=model,
            level=level,
            lower_tail=lower_tail,
            by=by,
        )

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Saves all fitted groups together using data-only member archives."""
        with objects.fallback(self, path, data_only):
            _staggered_archive.save(path, self._fitted, self._pool)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        checkpoints: abc.Collection[Checkpoint] = (),
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "StaggeredPredictor":
        """Restores predictors after checking ID routing and donor histories."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        groups, pool = _staggered_archive.load(
            path, _panels, checkpoints=checkpoints
        )
        result = cls(next(iter(groups.values())), pool=pool)
        result._groups = groups
        return result
