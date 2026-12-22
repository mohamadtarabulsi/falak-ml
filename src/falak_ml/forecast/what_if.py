# SPDX-License-Identifier: SUL-1.0
"""Ask a fitted predictor what happens if a known input changes."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _short_series
from falak_ml.forecast import _step_labels
from falak_ml.forecast import _what_if_checks as checks
from falak_ml.forecast import _what_if_plan as plans
from falak_ml.forecast._what_if_plan import Change
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor

_KEYS = ["unique_id", "ds"]
_SUMS = ["plan", "forecast", "difference"]
_CAUSE = (
    "This repeats patterns from the past and is no proof of cause. If the "
    "input used to change for a reason that also moved the target, the answer "
    "is wrong. falak_ml.effects estimates cause and effect."
)


@dataclasses.dataclass(frozen=True, eq=False)
class WhatIf:
    """Forecasts for changed inputs next to the forecast for the plan.

    Print it to read the answer.

    Attributes:
        table: One row per scenario, series and date. plan is the forecast for
            the planned inputs, forecast the one for the scenario, with low
            and high as its range if the predictor was calibrated. The models
            in use put the difference between lowest and highest.
            past_rows counts the past dates of the series on which the changed
            input was at least as far out, so 0 means never seen.
        totals: The same sums over all series and dates of each scenario.
        warnings: Reasons to doubt the answer, as pairs of scenario and text.
    """

    table: pd.DataFrame
    totals: pd.DataFrame
    warnings: tuple[tuple[str, str], ...]

    def report(self) -> str:
        """Answers the question of each scenario in a few sentences."""
        lines = []
        for row in self.totals.itertuples():
            lines += [f"What if {row.scenario}?", f"  {_answer(row)}"]
            rows = self.table[self.table["scenario"] == row.scenario]
            lines += [f"  {text}" for text in _detail(rows, row)]
            lines += [
                f"  Careful: {text}"
                for name, text in self.warnings
                if name == row.scenario
            ]
        return "\n".join([*lines, "", _CAUSE])

    def __str__(self):
        return self.report()


def _answer(row) -> str:
    """Says how the total forecast moves."""
    if not row.difference:
        return f"The total forecast stays at {plain.number(row.plan)}."
    side = "rises" if row.difference > 0 else "falls"
    share = (
        f" ({plain.percent(row.percent)})" if np.isfinite(row.percent) else ""
    )
    return (
        f"The total forecast {side} by {plain.number(abs(row.difference))}"
        f"{share}, from {plain.number(row.plan)} to "
        f"{plain.number(row.forecast)}."
    )


def _detail(rows: pd.DataFrame, total) -> list[str]:
    """Adds the spread between models and the series that moves most."""
    lines = []
    if total.lowest < total.highest:
        lines.append(
            "The models in use put the change between "
            f"{plain.number(total.lowest)} and {plain.number(total.highest)}."
        )
    moves = rows.groupby("unique_id", sort=False)["difference"].sum()
    if len(moves) > 1 and moves.any():
        top = moves.abs().idxmax()
        lines.append(f"{top} moves most, by {plain.signed(moves[top])}.")
    return lines


@dataclasses.dataclass(frozen=True)
class _Mix:
    """Forecasts of the deployed models for one set of inputs."""

    frames: dict[str, pd.DataFrame]
    counts: dict[str, int]

    @property
    def blend(self) -> pd.DataFrame:
        """Combines the models with their frozen votes."""
        return fitting.combine(self.frames, self.counts)

    def moves(self, base: "_Mix", names: abc.Iterable[str]) -> np.ndarray:
        """Returns each model's difference from another set of inputs."""
        return np.column_stack(
            [
                self.frames[name]["prediction"]
                - base.frames[name]["prediction"]
                for name in names
            ]
        )


def _mix(fit: fitting.Fit, inputs: pd.DataFrame, base: _Mix | None) -> _Mix:
    """Runs every model with a vote, except those that never see inputs."""
    frames = {}
    for name in fit.counts:
        if base is not None and checks.blind(fit.recipes[name]):
            frames[name] = base.frames[name]
        else:
            frames[name] = fit.predict(inputs, name).assign(model=name)
    return _Mix(frames, fit.counts)


def _ignoring(fit, plan, base: _Mix, moved: _Mix, columns) -> list[str]:
    """Names the models whose forecast does not depend on some inputs."""
    names = [name for name in fit.counts if not moved.moves(base, [name]).any()]
    # An unchanged forecast can also mean that the change was too small.
    unsure = [n for n in names if not checks.blind(fit.recipes[n])]
    reacts = _reacting(fit, plan, unsure, columns)
    return [name for name in names if name not in reacts]


def _reacting(fit, plan, names: list[str], columns) -> set[str]:
    """Finds models that react when the inputs move as far as they ever did."""
    if not names:
        return set()
    view = dataclasses.replace(fit, counts={n: fit.counts[n] for n in names})
    history = _short_series.panel(fit)
    low, high = (
        _mix(view, inputs, None)
        for inputs in checks.extremes(plan, history, columns)
    )
    return {name for name in names if high.moves(low, [name]).any()}


def _blindness(fit, ignoring: list[str], columns, moved: bool) -> list[str]:
    """Explains a difference that is zero or too small."""
    what, names = " and ".join(columns), ", ".join(ignoring)
    if len(ignoring) == len(fit.counts):
        return [
            f"The difference is zero because no model in use looks at {what} "
            f"({names}). It says nothing about the effect. Fit "
            "with models that use inputs, such as forecast.regression()."
        ]
    lines = []
    if ignoring:
        share = sum(fit.counts[name] for name in ignoring)
        share /= sum(fit.counts.values())
        lines.append(
            f"Models with {plain.percent(share)} of the weight never look at "
            f"{what} ({names}), so the difference may be too small."
        )
    if not moved:
        lines.append(
            f"The models do look at {what}, but learned no difference between "
            "these values."
        )
    return lines


def _scenario(
    fit: fitting.Fit,
    config: fitting.Config,
    plan: pd.DataFrame,
    base: _Mix,
    inputs: pd.DataFrame,
    level: float,
) -> tuple[pd.DataFrame, list[str]]:
    """Forecasts one scenario and collects the reasons to doubt it."""
    history = _short_series.panel(fit)
    columns = [key for key in config.known if not inputs[key].equals(plan[key])]
    moved = _mix(fit, inputs, base)
    ignoring = _ignoring(fit, plan, base, moved, columns)
    seen = checks.support(plan, inputs, history, columns)
    table = _compared(fit, base, moved, ignoring, level)
    table["past_rows"] = seen.groupby("row")["own"].min()
    warnings = [
        *_blindness(fit, ignoring, columns, table["difference"].any()),
        *checks.unseen(seen),
        *checks.confounded(history, columns, config.known, config.freq),
    ]
    return table, warnings


def _compared(fit, base: _Mix, moved: _Mix, ignoring, level) -> pd.DataFrame:
    """Puts the forecasts for the plan and one scenario side by side."""
    points = moved.blend
    table = points[_KEYS].copy()
    table["plan"] = base.blend["prediction"]
    table["forecast"] = points["prediction"]
    table["difference"] = table["forecast"] - table["plan"]
    table["low"] = table["high"] = np.nan
    if fit.calibration is not None:
        ranges = calibration.intervals(
            fit, points, calibration.SCALED, level, 0.5
        )
        table["low"], table["high"] = ranges["lower"], ranges["upper"]
    votes = [name for name in fit.counts if name not in ignoring]
    spread = moved.moves(base, votes or list(fit.counts))
    table["lowest"], table["highest"] = spread.min(axis=1), spread.max(axis=1)
    totals = spread.sum(axis=0)
    table["_lowest"], table["_highest"] = totals.min(), totals.max()
    return table


def _totals(table: pd.DataFrame) -> pd.DataFrame:
    """Adds up each scenario over all series and dates."""
    groups = table.groupby("scenario", sort=False)
    totals = groups[_SUMS].sum()
    share = totals["difference"] / totals["plan"].abs().replace(0, np.nan)
    totals.insert(3, "percent", share)
    totals["lowest"] = groups["_lowest"].first()
    totals["highest"] = groups["_highest"].first()
    return totals.reset_index()


def what_if(
    predictor: Predictor,
    future: DataSource,
    changes: Change | abc.Sequence[Change] | abc.Mapping,
    *,
    level: float = 0.8,
) -> WhatIf:
    """Compares the forecast for a plan with forecasts for changed plans.

    The fitted models stay as they are. Each scenario edits the inputs that
    are known ahead, such as prices or promotions, and forecasts again. The
    answer shows what the models learned from the past. It is no proof that
    the change would cause the difference.

    Args:
        predictor: Fitted Predictor with inputs declared as known.
        future: The plan, in the same form as for predict.
        changes: One Change, a list of changes that happen together, or a
            mapping from a name for each scenario to either of them. A change
            may also be a mapping with the same fields.
        level: Share of outcomes that the range of a forecast should hold.

    Returns:
        Both forecasts side by side, the total effect and reasons to doubt it.

    Raises:
        ValueError: If the predictor knows no inputs ahead, or a change names
            another column, matches no planned row or changes nothing.
    """
    known = predictor.input_schema["known"]
    if not known:
        raise ValueError(
            "This predictor has no inputs to change. Fit one with "
            'Predictor(..., known=["price"]) first'
        )
    # pylint: disable-next=protected-access
    config, fit = predictor._config, predictor._state
    plan = plans.read(future, known).sort_values(_KEYS, ignore_index=True)
    inputs = _step_labels.encoded(config, plan)
    base = _mix(fit, inputs, None)
    tables, warnings = [], []
    for name, edits in plans.scenarios(changes).items():
        edited = plans.edit(plan, name, edits, known)
        table, doubts = _scenario(
            fit,
            config,
            inputs,
            base,
            inputs.assign(**edited[list(known)]),
            level,
        )
        tables.append(table.assign(scenario=name))
        warnings += [(name, text) for text in doubts]
    table = _step_labels.decoded(config, pd.concat(tables, ignore_index=True))
    front = ["scenario", *_KEYS, *_SUMS]
    shown = [name for name in table if name[0] != "_" and name not in front]
    return WhatIf(table[[*front, *shown]], _totals(table), tuple(warnings))
