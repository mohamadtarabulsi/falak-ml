# SPDX-License-Identifier: SUL-1.0
"""Combines frozen first-stage learners using disjoint validation windows."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _balanced
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _layered_archive as archive
from falak_ml.forecast import objects
from falak_ml.forecast import _layered_points_io as storage
from falak_ml.forecast import _objective
from falak_ml.forecast import _sized
from falak_ml.forecast import _validation
from falak_ml.forecast import automatic
from falak_ml.forecast import runner
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor
from falak_ml.forecast.stack import fit_learner
from falak_ml.forecast.stack import predict_learner

_LEARNERS = ("layer1_mean", "layer1_median", "layer1_greedy", "layer1_ridge")
_RESERVED = {"auto", "vote", "ensemble", "layered", *_LEARNERS}


@dataclasses.dataclass(frozen=True, eq=False)
class _Group:
    """Models and votes retained at the start of the test block."""

    ridge: _sized.Sized | pipeline.Pipeline
    first: np.ndarray
    second: np.ndarray

    def transform(
        self, panel: _blends_grid.Panel, positions: np.ndarray
    ) -> np.ndarray:
        """Adds four first-stage predictions to the original feature set."""
        points = panel.points[positions]
        middle = points.shape[1] // 2
        pair = [(points.shape[1] - 1) // 2, middle]
        median = np.partition(points, pair, axis=1)[:, pair]
        return np.column_stack(
            (
                points,
                automatic.weighted_average(points, np.ones(points.shape[1])),
                automatic.weighted_average(median, np.ones(2)),
                automatic.weighted_average(points, self.first),
                predict_learner(panel, positions, self.ridge),
            )
        )


@dataclasses.dataclass(frozen=True, eq=False)
class LayeredEnsemble:
    """A frozen blend with evidence for each learning stage.

    Attributes:
        future: The blend's forecasts at the shared live origin.
        backtest: Held-out forecasts for all candidates, learners and blend.
        leaderboard: Test scores and corresponding selection block scores.
        weights: Per-group greedy votes for the first and second stages.
        counts: Per-group counts of observations used in each block.
        selection_start: First origin reserved for the second stage.
        test_start: First origin reserved for evaluation.
    """

    future: pd.DataFrame
    backtest: pd.DataFrame
    leaderboard: pd.DataFrame
    weights: pd.DataFrame
    counts: pd.DataFrame
    selection_start: pd.Timestamp
    test_start: pd.Timestamp
    _names: tuple[str, ...]
    _by: tuple[str, ...]
    _groups: dict[tuple, _Group]

    _panel: _blends_grid.Panel = dataclasses.field(repr=False)
    _objective: _objective.Objective
    _windows: tuple[int, int]

    @objects.writes
    def save(self, path, *, data_only: bool = False) -> None:
        """Writes a checked archive with frozen parameters and reports."""
        with objects.fallback(self, path, data_only):
            storage.save(self, path, _evaluate, _Group, _RESERVED, _LEARNERS)

    @classmethod
    @objects.reads
    def load(
        cls, path, *, trusted: bool = False, sha256: str | None = None
    ) -> "LayeredEnsemble":
        """Validates the archive and restores the ensemble without refitting."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return storage.load(path, _evaluate, _Group, _RESERVED, _LEARNERS)

    def apply(
        self, future: pd.DataFrame, *others: pd.DataFrame
    ) -> pd.DataFrame:
        """Blends new candidate forecasts at one origin without retraining."""
        panel = _blends_grid.align((future, *others), self._names)
        if panel.rows["origin"].iat[0] < self.test_start:
            raise ValueError("Cannot apply a blend before its test cutoff")
        predictions = np.empty(len(panel.rows))
        for key, positions in _blends_grid.groups(panel.rows, self._by).items():
            if key not in self._groups:
                raise ValueError(f"No fitted weights for group {key}")
            group = self._groups[key]
            features = group.transform(panel, positions)
            predictions[positions] = automatic.weighted_average(
                features, group.second
            )
        return panel.rows.assign(model="layered", prediction=predictions)


def _align(
    run: runner.Run | Predictor,
    others: tuple[runner.Run, ...],
    future: DataSource | None,
    candidates: abc.Sequence[str] | None,
) -> _blends_grid.Panel:
    """Selects individual candidates and verifies complete historical grids."""
    names = (
        None
        if candidates is None
        else _blends_grid.labels(candidates, "candidates")
    )
    if names is not None and _RESERVED.intersection(names):
        raise ValueError("Use individual candidates with nonreserved names")
    if isinstance(run, Predictor):
        if others:
            raise ValueError("Pass a Predictor on its own")
        names = run.model_names[:-1] if names is None else names
        if len(names) < 2:
            raise ValueError("Expected at least two candidates")
        forecasts = pd.concat(
            [run.predict(future, model=name) for name in names],
            ignore_index=True,
        )
        panel = _blends_grid.align(
            (forecasts,), names, (run.validation_predictions(),)
        )
    else:
        runs = (run, *others)
        if future is not None or not all(
            isinstance(item, runner.Run) for item in runs
        ):
            raise ValueError("Expected Runs without future= or one Predictor")
        panel = _blends_grid.align(
            tuple(item.future for item in runs),
            names,
            tuple(item.backtest for item in runs),
        )
    if _RESERVED.intersection(panel.names):
        raise ValueError("Choose nonreserved model names")
    return panel


def _votes(
    rows: pd.DataFrame,
    points: np.ndarray,
    size: int,
    objective: _objective.Objective,
) -> np.ndarray:
    """Optimizes a convex combination on one released block."""
    return automatic.select_weights(
        points,
        rows["actual"].to_numpy(),
        rows["reference"].to_numpy(),
        size,
        objective,
        _balanced.Groups.from_rows(rows) if objective.balanced else None,
    )


def _cutoffs(
    rows: pd.DataFrame,
    selection_windows: int,
    test_windows: int,
) -> tuple[pd.Timestamp, pd.Timestamp, tuple[np.ndarray, ...]]:
    """Purges labels not yet released at each stage's decision time."""
    origin = rows["origin"]
    released = rows.groupby("origin")["available_at"].transform("max")
    dates = origin[released.notna()].drop_duplicates().sort_values()
    validation = _validation.positive(selection_windows, "selection_windows")
    test = _validation.positive(test_windows, "test_windows")
    if len(dates) <= validation + test:
        raise ValueError("Need earlier training windows before selection")
    selection_start = dates.iloc[-test - validation]
    test_start = dates.iloc[-test]
    blocks = (
        (released < selection_start).to_numpy(),
        ((origin >= selection_start) & (released < test_start)).to_numpy(),
        ((origin >= test_start) & (released < origin.max())).to_numpy(),
        released.isna().to_numpy(),
    )
    return selection_start, test_start, blocks


def _frame(
    rows: pd.DataFrame,
    names: tuple[str, ...],
    predictions: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:
    """Returns a complete comparison on the released rows of one block."""
    return pd.concat(
        [
            rows.loc[mask].assign(model=name, prediction=values[mask])
            for name, values in zip(
                (*names, *_LEARNERS, "layered"), predictions.T
            )
        ],
        ignore_index=True,
    )


def layered_ensemble(
    run: runner.Run | Predictor,
    *others: runner.Run,
    future: DataSource | None = None,
    selection_windows: int = 3,
    test_windows: int = 2,
    by: abc.Sequence[str] = ("horizon",),
    ensemble_size: int = 10,
    min_samples: int = 2,
    metric: _objective.Metric = "mae",
    direction: bool = False,
    direction_penalty: float | None = None,
    candidates: abc.Sequence[str] | None = None,
) -> LayeredEnsemble:
    """Learns a two-stage point ensemble with a held-out leaderboard.

    Args:
        run: A completed run, or a fitted Predictor with validation rows.
        *others: Additional runs with the same origins and target grid.
        future: Known covariates to pass to a Predictor for live forecasts.
        selection_windows: Origins reserved for choosing the second mix.
        test_windows: Final origins reserved for comparing all forecasts.
        by: Group weights by horizon, unique_id, both, or neither.
        ensemble_size: Maximum number of greedy votes per stage and group.
        min_samples: Required released training and selection rows per group.
        metric: Forecast loss used by greedy voting and the leaderboard.
        direction: Select for fewer wrong directions before forecast error.
        direction_penalty: Optional cost of a directional miss in loss units.
        candidates: Base forecasts in tie-break order.

    Returns:
        Frozen learners, forecasts and a test leaderboard. Each stage uses
        complete origins released strictly before the next stage begins.
    """
    size = _validation.positive(ensemble_size, "ensemble_size")
    minimum = _validation.positive(min_samples, "min_samples")
    objective = _objective.Objective(direction, metric, direction_penalty)
    dimensions = _blends_grid.labels(by, "by")
    if set(dimensions).difference({"unique_id", "horizon"}):
        raise ValueError("Group by unique_id, horizon or both")
    panel = _align(run, others, future, candidates)
    return _evaluate(
        panel,
        dimensions,
        objective,
        selection_windows,
        test_windows,
        size,
        minimum,
    )


def _evaluate(
    panel,
    dimensions,
    objective,
    selection_windows,
    test_windows,
    size=1,
    minimum=1,
    *,
    frozen=None,
):
    """Fits or replays the two layers and rebuilds their reports."""
    rows = panel.rows
    selection_start, test_start, blocks = _cutoffs(
        rows, selection_windows, test_windows
    )
    names = (*panel.names, *_LEARNERS)
    predictions = np.empty((len(rows), len(names) + 1))
    groups = {}
    weights = []
    counts = []
    for key, positions in _blends_grid.groups(rows, dimensions).items():
        train, validation, test, _ = (
            positions[mask[positions]] for mask in blocks
        )
        if min(len(train), len(validation)) < minimum or test.size == 0:
            raise ValueError(
                f"Insufficient fully released windows for group {key}. "
                "Increase window counts or spacing between origins."
            )
        if frozen is None:
            estimator = pipeline.make_pipeline(
                preprocessing.StandardScaler(), linear_model.Ridge(solver="svd")
            )
            layer = _Group(
                fit_learner(panel, train, (), estimator, minimum),
                _votes(rows.iloc[train], panel.points[train], size, objective),
                np.array([]),
            )
            features = layer.transform(panel, positions)
            second = _votes(
                rows.iloc[validation],
                features[blocks[1][positions]],
                size,
                objective,
            )
        else:
            layer = frozen[key]
            ridge = layer.ridge
            if isinstance(ridge, _sized.Sized):
                ridge = ridge.estimator
            if ridge[0].n_samples_seen_ != len(train):
                raise ValueError("Inconsistent training sample count")
            features = layer.transform(panel, positions)
            second = layer.second
        groups[key] = dataclasses.replace(layer, second=second)
        predictions[positions, :-1] = features
        predictions[positions, -1] = automatic.weighted_average(
            features, second
        )
        metadata = dict(zip(dimensions, key))
        counts.append(
            {
                **metadata,
                "train": len(train),
                "selection": len(validation),
                "test": len(test),
            }
        )
        for stage, votes in enumerate((layer.first, second), start=1):
            for name, count in zip(names, votes):
                weights.append(
                    {
                        **metadata,
                        "stage": stage,
                        "model": name,
                        "votes": int(count),
                        "weight": count / votes.sum(),
                    }
                )
    backtest = _frame(rows, panel.names, predictions, blocks[2])
    validation_rows = _frame(rows, panel.names, predictions, blocks[1])
    selection_scores = objective.leaderboard(validation_rows)
    board = objective.leaderboard(backtest).merge(
        selection_scores.add_prefix("selection_").rename(
            columns={"selection_model": "model"}
        ),
        on="model",
        validate="one_to_one",
    )
    live = rows.loc[blocks[3]].drop(columns=_blends_grid.TRUTH)
    forecasts = live.assign(
        model="layered", prediction=predictions[blocks[3], -1]
    ).reset_index(drop=True)
    return LayeredEnsemble(
        forecasts,
        backtest,
        board,
        pd.DataFrame(weights),
        pd.DataFrame(counts),
        selection_start,
        test_start,
        panel.names,
        dimensions,
        groups,
        archive.compact(panel),
        objective,
        (selection_windows, test_windows),
    )
