# SPDX-License-Identifier: SUL-1.0
"""Compares models on rows they haven't seen and keeps the best mix."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.survival import _clocks
from falak_ml.survival import _curves
from falak_ml.survival import _factors
from falak_ml.survival import _mixes
from falak_ml.survival import _reading
from falak_ml.survival import _scores
from falak_ml.survival import _survival_reports
from falak_ml.survival import _traps
from falak_ml.survival import catalog
from falak_ml.tables import _columns
from falak_ml.tables import _folds
from falak_ml.tables import _reports
from falak_ml.tables import _training

_LEAST = 3
_STEPS = 300
_CHECKED = 20_000


@dataclasses.dataclass(frozen=True, eq=False)
class Fitted:
    """Everything a fitted predictor needs, replaced as a whole.

    Attributes:
        clock: How to read time from new rows.
        columns: How to read each input.
        parts: Encoders and models, whose predictions are averaged.
        weights: Weight of each model.
        board: Scores of all models.
        rows: Held-out rows as entry, duration and event.
        places: Position and fold of each held-out row.
        curves: Mixed curves of the held-out rows.
        outcome: Times at which curves were scored.
        grid: Times at which curves of new rows are read.
        times: Times to report when the user names none.
        importance: Ranked inputs.
        effects: Values with the lowest and the highest chance.
        failures: Reason for each model that could not be trained.
        ordered: Whether tests used later rows than training.
        total: Number of rows and events.
    """

    clock: _clocks.Clock
    columns: tuple[_columns.Column, ...]
    parts: list[_training.Part]
    weights: dict[str, float]
    board: pd.DataFrame
    rows: np.ndarray
    places: pd.DataFrame
    curves: np.ndarray
    outcome: _scores.Outcome
    grid: np.ndarray
    times: list[float]
    importance: pd.DataFrame
    effects: pd.DataFrame
    failures: dict[str, str]
    ordered: bool
    total: tuple[int, int]

    @property
    def middle(self) -> float:
        """The time in the middle of those to report."""
        return self.times[len(self.times) // 2]


@dataclasses.dataclass(frozen=True)
class Request:
    """What the user asked for when creating and fitting a predictor."""

    clock: _clocks.Clock
    group: str | None
    roles: dict[str, str]
    lineup: dict[str, Any]
    folds: int
    time_limit: float | None
    jobs: int | None


def _starts(request: Request, frame: pd.DataFrame) -> pd.Series | None:
    """Returns the dates that order the rows, if there are enough."""
    clock = request.clock
    if request.group or not isinstance(clock, _clocks.Dates):
        return None
    starts = _reading.dates(frame[clock.start])
    return starts if starts.nunique() > request.folds else None


def _splits(request: Request, frame: pd.DataFrame, event: np.ndarray):
    """Returns folds whose training rows hold enough events."""
    starts = _starts(request, frame)
    groups = frame[request.group] if request.group else None
    splits = _folds.split(
        event.astype(int), not event.all(), request.folds, groups, starts
    )
    kept = [pair for pair in splits if event[pair[0]].sum() >= _LEAST]
    if len(kept) < 2:
        raise ValueError(
            "Too few events to train on some rows and test on others. Add "
            "rows or pass fewer folds"
        )
    return kept, starts is not None


def _grid(rows: np.ndarray) -> np.ndarray:
    """Returns times close enough to read a curve anywhere between them."""
    ends = np.unique(rows[:, _curves.DURATION])
    even = np.linspace(0, ends[-1], _STEPS // 3 + 1)
    levels = np.linspace(0, 1, _STEPS)
    near = np.quantile(ends, levels, method="nearest")
    grid = np.union1d(near, even)
    return grid[grid > 0]


def _choose(outcome, actual, results):
    """Scores each model and their mix, and returns the winner's weights."""
    candidates = {
        name: curves
        for name, curves in results.predictions.items()
        if name != catalog.BASELINE
    }
    if not candidates:
        raise ValueError(f"No model could be trained: {results.failures}")
    scored, mixed = dict(results.predictions), {}
    if len(candidates) > 1:
        scored["ensemble"], mixed = _mixes.honest(
            outcome, actual, candidates, results.folds
        )
    board = _reports.board(outcome, actual, scored, results.seconds)
    names = board.loc[board["model"] != catalog.BASELINE, "model"]
    best = names.iat[0]
    weights = mixed if best == "ensemble" else {best: 1.0}
    board["weight"] = board["model"].map(weights).fillna(0.0)
    return board, weights, scored[best]


def _warn(request: Request, frame, inputs, columns, rows) -> None:
    """Looks for traps in a sample of the rows."""
    chosen = np.random.default_rng(0).permutation(len(rows))[:_CHECKED]
    clock, inputs, rows = request.clock, inputs.iloc[chosen], rows[chosen]
    frame = frame.iloc[chosen]
    dates = {
        column.name: _columns.read_dates(inputs[column.name])
        for column in columns
        if column.role == "date"
    }
    if isinstance(clock, _clocks.Dates):
        dates[clock.start] = _reading.dates(frame[clock.start])
        if clock.entry is None:
            _traps.check_start(clock, frame, rows)
    used = [column.name for column in columns if column.role != "ignored"]
    encoded = _columns.Encoder(columns).fit(inputs).transform(inputs)
    _traps.check_inputs(inputs[used], encoded, dates, rows)


def learn(request: Request, frame: pd.DataFrame) -> Fitted:
    """Runs every step from raw rows to the chosen models."""
    clock = request.clock
    rows = clock.read(frame)
    apart = [*clock.columns(frame), request.group]
    inputs = frame.drop(columns=[name for name in apart if name in frame])
    columns = _columns.inspect(inputs, request.roles)
    _warn(request, frame, inputs, columns, rows)
    splits, ordered = _splits(request, frame, rows[:, _curves.EVENT] > 0)
    tested = np.concatenate([test for _, test in splits])
    outcome = _scores.Outcome(_scores.score_times(rows[tested]))
    table = _training.Table(inputs, rows, outcome, columns)
    results = table.compare(
        request.lineup, splits, request.jobs, request.time_limit
    )
    actual = rows[results.rows]
    board, weights, curves = _choose(outcome, actual, results)
    times = _survival_reports.usual_times(outcome.times[-1])
    judges = _factors.Judges.sample(results, inputs, rows, weights)
    used = [column for column in columns if column.role != "ignored"]
    ranked = _factors.importance(
        judges, outcome, [column.name for column in used]
    )
    order = ranked["input"].tolist()
    used.sort(key=lambda item: order.index(item.name))
    parts = results.parts
    if ordered:
        # Averaging folds would favor models that saw only the first rows.
        parts = [table.refit({name: request.lineup[name] for name in weights})]
    return Fitted(
        clock=clock,
        columns=columns,
        parts=parts,
        weights=weights,
        board=board,
        rows=actual,
        places=pd.DataFrame({"row": results.rows, "fold": results.folds}),
        curves=curves,
        outcome=outcome,
        grid=_grid(rows),
        times=times,
        importance=ranked,
        effects=_factors.effects(judges, times[len(times) // 2], used),
        failures=results.failures,
        ordered=ordered,
        total=(len(rows), int(rows[:, _curves.EVENT].sum())),
    )
