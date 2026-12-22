# SPDX-License-Identifier: SUL-1.0
"""Learns forecast combinations from previously released outcomes."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _balanced
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _objective
from falak_ml.forecast import _validation
from falak_ml.forecast import automatic
from falak_ml.forecast import runner

_DIMENSIONS = ("unique_id", "horizon")


def _average(matrix: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Keeps zero-weight candidates out of the range of the weighted mean."""
    active = counts > 0
    return automatic.weighted_average(matrix[:, active], counts[active])


@dataclasses.dataclass(frozen=True, eq=False)
class Blend:
    """Rolling estimates of ensemble performance and frozen final weights.

    Attributes:
        backtest: Point forecasts using weights fitted at each past origin.
        future: The combined point forecast at cutoff.
        leaderboard: Scores for the blend and all candidates on the same rows.
        weights: Model weights, released row counts and cold-start flags by
            origin and group. Includes candidates with zero weight.
        cutoff: Earliest origin where the final weights may be used.
    """

    backtest: pd.DataFrame
    future: pd.DataFrame
    leaderboard: pd.DataFrame
    weights: pd.DataFrame
    cutoff: pd.Timestamp
    _by: tuple[str, ...] = dataclasses.field(repr=False)
    _names: tuple[str, ...] = dataclasses.field(repr=False)
    _counts: dict = dataclasses.field(repr=False)

    def apply(
        self, future: pd.DataFrame, *others: pd.DataFrame
    ) -> pd.DataFrame:
        """Combines new candidate predictions with the frozen final weights.

        Args:
            future: Forecast rows from predict() or the future field of a run.
            *others: Further frames, all at the same origin as future.

        Returns:
            One point forecast per series and lead, labelled "blend".

        Raises:
            ValueError: Missing candidates, inconsistent forecasts, an origin
                before cutoff or a group without learned weights.
        """
        panel = _blends_grid.align((future, *others), self._names)
        if panel.rows["origin"].iat[0] < self.cutoff:
            raise ValueError("Cannot apply weights before their cutoff")
        predictions = np.empty(len(panel.rows))
        for key, positions in _blends_grid.groups(panel.rows, self._by).items():
            if key not in self._counts:
                raise ValueError(f"No fitted weights for group {key}")
            predictions[positions] = _average(
                panel.points[positions], self._counts[key]
            )
        return panel.rows.assign(model="blend", prediction=predictions)


@dataclasses.dataclass(frozen=True)
class _Policy:
    """Selection settings shared by all groups and origins."""

    objective: _objective.Objective
    size: int
    minimum: int

    def fit(
        self, panel: _blends_grid.Panel, released: np.ndarray
    ) -> np.ndarray:
        """Fits on released positions only, weighting equally at cold start."""
        if len(released) < self.minimum:
            return np.ones(len(panel.names), dtype=int)
        rows = panel.rows.iloc[released]
        groups = None
        if self.objective.balanced is not None:
            groups = _balanced.Groups.from_rows(rows)
        return automatic.select_weights(
            panel.points[released],
            rows["actual"].to_numpy(),
            rows["reference"].to_numpy(),
            self.size,
            self.objective,
            groups,
        )


def _walk(
    panel: _blends_grid.Panel, by: tuple[str, ...], policy: _Policy
) -> Blend:
    """Replays selection before each forecast, then freezes the last fit."""
    predictions = np.empty(len(panel.rows))
    weights = []
    final = {}
    for key, date, block, released, changed in _blends_grid.updates(
        panel.rows, by
    ):
        stop = len(released)
        if changed:
            final[key] = policy.fit(panel, released)
        counts = final[key]
        predictions[block] = _average(panel.points[block], counts)
        shares = counts / counts.sum()
        weights.extend(
            (date, *key, model, weight, stop, stop < policy.minimum)
            for model, weight in zip(panel.names, shares)
        )

    rows = panel.rows.assign(model="blend", prediction=predictions)
    known = rows["actual"].notna()
    backtest = rows[known].reset_index(drop=True)
    future = (
        rows[~known].drop(columns=_blends_grid.TRUTH).reset_index(drop=True)
    )
    scored = pd.concat([panel.history, backtest], ignore_index=True)
    columns = ["origin", *by, "model", "weight", "n_released", "cold_start"]
    return Blend(
        backtest=backtest,
        future=future,
        leaderboard=policy.objective.leaderboard(scored),
        weights=pd.DataFrame(weights, columns=columns),
        cutoff=future["origin"].iat[0],
        _by=by,
        _names=panel.names,
        _counts=final,
    )


def blend(
    run: runner.Run,
    *others: runner.Run,
    by: abc.Sequence[str] = _DIMENSIONS,
    metric: _objective.Metric = "balanced",
    direction: bool = False,
    direction_penalty: float | None = None,
    ensemble_size: int = 16,
    min_samples: int = 3,
    candidates: abc.Sequence[str] | None = None,
) -> Blend:
    """Combines complete runs with expanding, release-aware validation.

    Args:
        run: Historical and future predictions from forecast.run().
        *others: Additional runs with matching targets and distinct models.
        by: Any subset of ("unique_id", "horizon"). Use () for one global fit.
        metric: "balanced", a Ranking, "mae" or "smape".
        direction: Prioritize direction, breaking ties by "mae" or "smape".
        direction_penalty: Cost per miss added to "mae" or "smape". Use
            instead of direction=True.
        ensemble_size: Maximum greedy selections with replacement. The best
            prefix determines weights, which may concentrate on one candidate.
        min_samples: Released rows needed per group before fitting. Smaller
            samples use the arithmetic mean of all candidate forecasts.
        candidates: Distinct model names in tie-breaking order. Defaults to
            alphabetical order excluding "auto", "ensemble" and "vote".

    Returns:
        A Blend with rolling performance, weight history and future forecasts.

    Raises:
        ValueError: Invalid settings, inconsistent grids or fewer than two
            distinct eligible candidates.
    """
    runs = (run, *others)
    if not all(isinstance(item, runner.Run) for item in runs):
        raise ValueError("Expected Run results from forecast.run()")
    dimensions = _blends_grid.labels(by, "by")
    if not set(dimensions).issubset(_DIMENSIONS):
        raise ValueError("Group by unique_id, horizon or both")
    policy = _Policy(
        _objective.Objective(direction, metric, direction_penalty),
        _validation.positive(ensemble_size, "ensemble_size"),
        _validation.positive(min_samples, "min_samples"),
    )
    names = (
        None
        if candidates is None
        else _blends_grid.labels(candidates, "candidates")
    )
    panel = _blends_grid.align(
        tuple(item.future for item in runs),
        names,
        tuple(item.backtest for item in runs),
    )
    return _walk(panel, dimensions, policy)
