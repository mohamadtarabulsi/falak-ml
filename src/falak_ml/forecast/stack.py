# SPDX-License-Identifier: SUL-1.0
"""Learns point corrections and quantile combinations from released errors."""

from collections import abc
import dataclasses
from typing import TypeAlias

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import _arrays
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _distributions
from falak_ml.forecast import _pooled_quantiles
from falak_ml.forecast import _quantile_trees
from falak_ml.forecast import _sized
from falak_ml.forecast import _stack_choice
from falak_ml.forecast import _validation
from falak_ml.forecast import distribution
from falak_ml.forecast import learner_input
from falak_ml.forecast import ranking
from falak_ml.forecast import runner
from falak_ml.forecast import stack_quantiles

_TREES = {
    "boosted": _quantile_trees.QuantileTrees,
    "pooled": _pooled_quantiles.PooledQuantiles,
}
_Fit: TypeAlias = (
    base.BaseEstimator
    | _sized.Sized
    | np.ndarray
    | _quantile_trees.QuantileTrees
    | _pooled_quantiles.PooledQuantiles
    | None
)


def fit_learner(
    panel: _blends_grid.Panel,
    released: np.ndarray,
    levels: tuple[float, ...],
    estimator: base.BaseEstimator | None,
    minimum: int,
    sample_weight: np.ndarray | None = None,
    method: str = "linear",
) -> _Fit:
    """Fits one fresh learner per group, or averages at cold start."""
    if len(released) < minimum:
        if levels:
            return np.full(len(panel.names), 1 / len(panel.names))
        return None
    points = panel.points[released]
    rows = panel.rows.iloc[released]
    actual = rows["actual"].to_numpy()
    try:
        with np.errstate(over="raise", invalid="raise"):
            if levels and method in _TREES:
                return _TREES[method](levels).fit(
                    points, rows["reference"].to_numpy(), actual, sample_weight
                )
            if levels:
                return stack_quantiles.fit(
                    points, actual, levels, sample_weight
                )
            reference = rows["reference"].to_numpy()
            changes = points - reference[:, None]
            errors = actual - _stack_choice.center(points)
            ids = rows["unique_id"].to_numpy()
            return _sized.fit(estimator, changes, errors, ids, reference)
    except FloatingPointError as error:
        raise ValueError("Stack training exceeds float64") from error


def predict_learner(
    panel: _blends_grid.Panel, positions: np.ndarray, fitted: _Fit
) -> np.ndarray:
    """Applies an existing fit to the group's candidate forecasts only."""
    points = panel.points[positions]
    if isinstance(fitted, np.ndarray):
        return stack_quantiles.predict(points, fitted)
    if isinstance(fitted, tuple(_TREES.values())):
        return fitted.predict(
            points, panel.rows["reference"].to_numpy()[positions]
        )
    center = _stack_choice.center(points)
    if fitted is None:
        return center
    rows = panel.rows.iloc[positions]
    try:
        with np.errstate(over="raise", invalid="raise"):
            changes = points - rows["reference"].to_numpy()[:, None]
            if isinstance(fitted, _sized.Sized):
                ids = rows["unique_id"].to_numpy()
                return center + fitted.predict(changes, ids)
            # Fits from older files saw every series in its own units.
            correction = fitted.predict(changes)
            return center + _arrays.numeric(
                correction, center.shape, "correction"
            )
    except FloatingPointError as error:
        raise ValueError("Stack prediction exceeds float64") from error


def _output(
    rows: pd.DataFrame, levels: tuple[float, ...], predictions: np.ndarray
) -> pd.DataFrame:
    if levels:
        rows = _distributions.expand(rows, "quantile", np.asarray(levels))
    label = "quantile_ensemble" if levels else "stack"
    return rows.assign(model=label, prediction=predictions.ravel())


@dataclasses.dataclass(frozen=True, eq=False)
class Stack:
    """Rolling forecast results with a frozen learner for each group.

    Attributes:
        backtest: Ensemble predictions at historical origins.
        future: Combined forecasts at cutoff.
        leaderboard: Historical scores for the ensemble and each candidate.
        fits: Counts of released target rows and cold-start flags by group
            and origin. Linear quantile fits include each candidate's weight.
            For points, plain names the best of the mean and the candidates,
            and share says how far the forecast moved to the corrected one.
        cutoff: Earliest origin for applying the final learners.
    """

    backtest: pd.DataFrame
    future: pd.DataFrame
    leaderboard: pd.DataFrame
    fits: pd.DataFrame
    cutoff: pd.Timestamp
    _by: tuple[str, ...] = dataclasses.field(repr=False)
    _names: tuple[str, ...] = dataclasses.field(repr=False)
    _levels: tuple[float, ...] = dataclasses.field(repr=False)
    _final: dict = dataclasses.field(repr=False)
    _mix: _stack_choice.Mix = dataclasses.field(
        default=_stack_choice.Mix(), repr=False
    )

    def apply(
        self, future: pd.DataFrame, *others: pd.DataFrame
    ) -> pd.DataFrame:
        """Uses the final fits on new forecasts at or after cutoff.

        Args:
            future: Output of predict() for points or probabilistic() for
                quantiles, with the same candidate names and quantile levels.
            *others: Further point forecasts at the same origin, if needed.

        Returns:
            Combined predictions for one forecast origin.
        """
        if self._levels:
            if others:
                raise ValueError("Provide one frame of quantile forecasts")
            panel, levels = stack_quantiles.align(future, self._names)
            if levels != self._levels:
                raise ValueError("Expected the fitted quantile levels")
        else:
            panel = _blends_grid.align((future, *others), self._names)
        if panel.rows["origin"].iat[0] < self.cutoff:
            raise ValueError("Cannot apply the stack before its cutoff")
        predictions = np.empty(panel.points.shape[:-1])
        for key, positions in _blends_grid.groups(panel.rows, self._by).items():
            if key not in self._final:
                raise ValueError(f"No fitted learner for group {key}")
            predictions[positions] = predict_learner(
                panel, positions, self._final[key]
            )
        if not self._levels:
            predictions = self._mix.forecast(panel, predictions)
        return _output(panel.rows, self._levels, predictions)


def _groups(by: abc.Sequence[str]) -> tuple[str, ...]:
    """Checks the columns whose groups get a fit of their own."""
    dimensions = _blends_grid.labels(by, "by")
    if not set(dimensions).issubset({"unique_id", "horizon"}):
        raise ValueError("Group by unique_id, horizon or both")
    return dimensions


def _walk(
    panel: _blends_grid.Panel,
    by: abc.Sequence[str],
    minimum: int,
    *,
    levels: tuple[float, ...] = (),
    evidence: stack_quantiles.Evidence | None = None,
    estimator: base.BaseEstimator | None = None,
    method: str = "linear",
    tested: bool = False,
) -> Stack:
    """Updates fits only when the set of released observations changes.

    With tested, forecasts come from the fits only where these did better than
    the candidates at earlier origins.
    """
    dimensions = _groups(by)
    minimum = _validation.positive(minimum, "min_samples")
    label = "quantile_ensemble" if levels else "stack"
    if label in panel.names:
        raise ValueError(f"Reserved candidate name {label!r}")
    predictions = np.empty(panel.points.shape[:-1])
    records = []
    final = {}
    learned = np.zeros(len(panel.rows), dtype=bool)
    for key, date, block, released, changed in _blends_grid.updates(
        panel.rows, dimensions
    ):
        sample_weight = None
        if evidence is not None:
            released, sample_weight = evidence.select(released, date)
            # Other leads can change per-series WQL denominators.
            changed = True
        stop = len(released)
        if changed:
            final[key] = fit_learner(
                panel,
                released,
                levels,
                estimator,
                minimum,
                sample_weight,
                method,
            )
        predictions[block] = predict_learner(panel, block, final[key])
        learned[block] = stop >= minimum
        details = (date, *key, stop, stop < minimum)
        if levels and method == "linear":
            records.extend(
                (*details, model, weight)
                for model, weight in zip(panel.names, final[key])
            )
        else:
            records.append(details)

    mixes = {}
    if tested:
        predictions, mixes = _stack_choice.apply(
            _stack_choice.Record(panel, predictions, learned, minimum)
        )
    rows = _output(panel.rows, levels, predictions)
    known = rows["actual"].notna()
    backtest = rows[known].reset_index(drop=True)
    future = (
        rows[~known].drop(columns=_blends_grid.TRUTH).reset_index(drop=True)
    )
    scored = pd.concat([panel.history, backtest], ignore_index=True)
    columns = ["origin", *dimensions, "n_released", "cold_start"]
    if levels:
        if method == "linear":
            columns.extend(["model", "weight"])
        board = distribution.distribution_scores(scored)
    else:
        board = ranking.rank(scored)
    fits = pd.DataFrame(records, columns=columns)
    for name in ("plain", "share") if mixes else ():
        fits[name] = [getattr(mixes[date], name) for date in fits["origin"]]
    origin = future["origin"].iat[0]
    return Stack(
        backtest=backtest,
        future=future,
        leaderboard=board,
        fits=fits,
        cutoff=origin,
        _by=dimensions,
        _names=panel.names,
        _levels=levels,
        _final=final,
        _mix=mixes.get(origin, _stack_choice.Mix()),
    )


def _names(candidates: abc.Sequence[str] | None) -> tuple[str, ...] | None:
    if candidates is None:
        return None
    return _blends_grid.labels(candidates, "candidates")


def stack(
    run: runner.Run,
    *others: runner.Run,
    estimator: base.BaseEstimator | None = None,
    by: abc.Sequence[str] = ("horizon",),
    min_samples: int = 8,
    candidates: abc.Sequence[str] | None = None,
    tested: bool = True,
) -> Stack:
    """Learns corrections to the mean of out-of-sample point predictions.

    Args:
        run: Historical and future predictions returned by run().
        *others: More runs with matching targets and distinct model names.
        estimator: Cloneable regressor, defaulting to standardized ridge.
            Features are each model's predicted change from the reference.
            The response is the actual minus the mean candidate prediction.
            Both are divided by the size of their series, measured on the
            released rows, so that large and small series count alike.
        by: Subset of ("unique_id", "horizon"). Use () for a shared learner.
        min_samples: Released forecast rows required per group before fitting.
        candidates: Model names in feature order. Defaults to alphabetical
            order excluding "auto", "ensemble" and "vote".
        tested: Whether to use the corrections only as far as they lowered
            the error at earlier origins. Without such evidence the forecast
            is the mean or the one candidate that did best so far. Pass False
            to correct the mean in any case.

    Returns:
        A Stack with rolling scores, final forecasts and a frozen apply().
    """
    runs = (run, *others)
    if not all(isinstance(item, runner.Run) for item in runs):
        raise ValueError("Expected Run results from forecast.run()")
    if estimator is None:
        estimator = pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge(solver="svd")
        )
    if not learner_input.regressor(estimator):
        raise ValueError("Expected a scikit-learn regressor")
    panel = _blends_grid.align(
        tuple(item.future for item in runs),
        _names(candidates),
        tuple(item.backtest for item in runs),
    )
    return _walk(panel, by, min_samples, estimator=estimator, tested=tested)


def quantile_ensemble(
    backtest: pd.DataFrame,
    future: pd.DataFrame,
    *,
    by: abc.Sequence[str] = ("horizon",),
    min_samples: int = 8,
    candidates: abc.Sequence[str] | None = None,
    average: str = "micro",
    horizon_weight: abc.Sequence[float] | None = None,
    method: str = "linear",
) -> Stack:
    """Minimizes historical pinball loss with noncrossing quantile forecasts.

    Args:
        backtest: Historical quantile predictions returned by probabilistic().
        future: Live predictions with the same models and quantile grid.
        by: Subset of ("unique_id", "horizon"). Use () for one global fit.
        method: 'linear' for convex weights shared across all levels, or
            'boosted' to fit a separate tree ensemble to each level's error
            relative to the mean forecast. 'pooled' predicts normalized changes
            using every candidate and level. Both tree methods sort forecasts
            to avoid crossings.
        min_samples: Released target rows per group before fitting.
            Each target counts once across all its quantile levels.
        candidates: Optional ordered subset of at least two candidate names.
        average: Fit on pooled pinball (micro) or mean per-series weighted
            quantile loss (macro). Series without released absolute target
            volume enter a macro fit once their denominator is positive.
        horizon_weight: Nonnegative coefficients indexed from lead one.
            Rows with zero weight do not count toward min_samples.

    Returns:
        A Stack with pinball loss, coverage and a fit history. All methods
        average candidates uniformly until min_samples are available.
        Per-level diagnostics report unweighted pinball and coverage.
    """
    if backtest is None:
        raise ValueError("Expected historical quantile predictions")
    if not isinstance(method, str) or method not in ("linear", *_TREES):
        raise ValueError("Expected method 'linear', 'boosted' or 'pooled'")
    panel, levels = stack_quantiles.align(future, _names(candidates), backtest)
    evidence = None
    if (
        horizon_weight is not None
        or not isinstance(average, str)
        or average != "micro"
    ):
        evidence = stack_quantiles.Evidence(panel.rows, horizon_weight, average)
    return _walk(
        panel, by, min_samples, levels=levels, evidence=evidence, method=method
    )
