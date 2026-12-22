# SPDX-License-Identifier: SUL-1.0
"""Estimates what a treatment changed when only some rows received it."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _effect_methods
from falak_ml.effects import _effect_reports
from falak_ml.effects import _estimates
from falak_ml.effects import _hidden
from falak_ml.effects import _learners
from falak_ml.effects import _reading
from falak_ml.effects import _scores
from falak_ml.forecast import _saved
from falak_ml.forecast import _validation
from falak_ml.forecast import data as sources


@dataclasses.dataclass(frozen=True, eq=False)
class _State:
    """Everything a fitted estimator reports, replaced as a whole."""

    facts: _effect_reports.Facts
    estimates: dict[str, _estimates.Estimate]
    chosen: str
    pretend: pd.DataFrame
    hidden: pd.DataFrame
    chances: pd.DataFrame
    pulls: pd.DataFrame


class EffectEstimator(_saved.Saved):
    """Measures the effect of something that was done to some rows.

    Each treated row is compared with similar untreated rows. The other
    columns must hold every important reason for the treatment that also
    changes the outcome, unless the treatment was handed out at random.
    """

    def __init__(
        self,
        treatment: str,
        outcome: str,
        *,
        random: bool = False,
        share: float | str | None = None,
        on: str = "all",
        treated=None,
        positive=None,
        group: str | None = None,
        roles: abc.Mapping[str, str] | None = None,
    ):
        """Names what was done and what it may have changed.

        Args:
            treatment: Column that says what was done, as two values such as
                yes and no, or as an amount such as a discount in percent.
            outcome: Column that may have changed, as a number or two values.
            random: Whether chance alone decided who was treated, as in an
                A/B test.
            share: Known chance of treatment, if chance decided. Either one
                number for every row or a column with the chance of each.
            on: "all" for the effect if every row were treated, or "treated"
                for the effect on the rows that were.
            treated: Treatment value that means yes. Recognized by default
                for 0 and 1, yes and no and similar pairs.
            positive: Outcome value that means yes, recognized the same way.
            group: Column whose rows belong together, such as a customer
                with several orders. Ranges then allow for that.
            roles: How to read chosen inputs instead of detecting it, as
                number, category, date, text or ignored. Ignore columns
                that were filled in after the treatment.
        """
        if on not in ("all", "treated"):
            raise ValueError('Expected on="all" or on="treated"')
        self._question = _reading.Question(
            treatment,
            outcome,
            treated,
            positive,
            group,
            share,
            dict(roles or {}),
        )
        self._random = bool(random) or share is not None
        self._on = on
        self._fit: _State | None = None

    @property
    def _state(self) -> _State:
        if self._fit is None:
            raise ValueError("Call fit first")
        return self._fit

    def fit(
        self,
        data: sources.DataSource,
        models: abc.Sequence[str] | abc.Mapping | None = None,
        *,
        learners: abc.Mapping | None = None,
        folds: int = 5,
        repeats: int = 3,
        pretend: int = 3,
        n_jobs: int | None = -1,
    ) -> "EffectEstimator":
        """Compares similar rows and checks the answer.

        Args:
            data: Table or file with one row per case.
            models: Names from effects.models(), or a mapping of names to
                functions. A function receives the inputs, the treatment and
                the outcome and returns the effect and its standard error.
            learners: Named pairs of scikit-learn models instead of the
                default ones. The first of each pair predicts numbers and
                the second predicts classes.
            folds: Parts that take turns as rows the models haven't seen.
            repeats: Random splits to average over.
            pretend: Fake treatments to test the method on. Zero skips them.
            n_jobs: Folds to train at once, or -1 for one per processor.

        Returns:
            This estimator. A failed fit keeps the previous one.
        """
        folds = _validation.positive(folds, "folds")
        repeats = _validation.positive(repeats, "repeats")
        if folds < 2 or pretend < 0:
            raise ValueError("Expected two folds or more and pretend >= 0")
        table = _reading.read(self._question, data, self._random)
        methods, chosen = _effect_methods.lineup(
            models, table.rows.two, self._random
        )
        design = _effect_methods.Design(
            table.share,
            self._on == "treated",
            _learners.lineup(learners),
            folds,
            n_jobs,
        )
        rounds = [
            _effect_methods.run(table.rows, methods, design, seed)
            for seed in range(repeats)
        ]
        self._fit = self._settle(
            table, methods, chosen, design, rounds, pretend
        )
        return self

    def _settle(self, table, methods, chosen, design, rounds, pretend):
        """Joins the repeats and runs the checks on the chosen method."""
        estimates = {
            name: _estimates.middle([item.estimates[name] for item in rounds])
            for name in methods
        }
        first, rows = rounds[0], table.rows
        exposure = _scores.exposure(first.comparison, estimates[chosen].effect)
        facts = _effect_reports.Facts(
            table.treatment,
            table.outcome,
            self._random,
            self._on == "treated",
            len(rows),
            int(first.kept.sum()),
            int(rows.treatment.sum()) if rows.two else 0,
            _usual(first.comparison),
            exposure,
            table.notes,
        )
        return _State(
            facts,
            estimates,
            chosen,
            _effect_methods.pretend(
                rows, first, (chosen, methods[chosen]), design, pretend
            ),
            _hidden.compare(first.comparison.rows, exposure),
            _chances(first, rows.two),
            pd.DataFrame({"row": table.kept[first.kept], "pull": first.pulls}),
        )

    @property
    def effect(self) -> float:
        """Change of the outcome caused by the treatment.

        For amounts, the change per unit. For two outcomes, the change of
        the chance, so 0.05 means five percentage points.
        """
        return self._state.estimates[self._state.chosen].effect

    def effect_range(self, level: float = 0.9) -> tuple[float, float]:
        """Returns the lower and upper end of the likely effects."""
        level = _estimates.check_level(level)
        return self._state.estimates[self._state.chosen].bounds(level)

    def leaderboard(self, level: float = 0.9) -> pd.DataFrame:
        """Lists the effect found by each method.

        The row named difference compares the groups as they are. Methods
        can't be ranked by their error, because the true effect is unknown.
        """
        level = _estimates.check_level(level)
        state = self._state
        rows = []
        for name, item in state.estimates.items():
            low, high = item.bounds(level)
            rows.append((name, item.effect, low, high, name == state.chosen))
        return pd.DataFrame(
            rows, columns=["model", "effect", "low", "high", "used"]
        )

    def overlap(self) -> pd.DataFrame:
        """Counts treated and untreated rows by their chance of treatment.

        A line with rows of one kind only has nothing to compare them with.
        """
        return self._state.chances.copy()

    def pretend_runs(self) -> pd.DataFrame:
        """Returns the effect found for fake treatments that do nothing."""
        return self._state.pretend.copy()

    def hidden_causes(self) -> pd.DataFrame:
        """Shows how far a hidden cause as strong as each input would move it.

        treatment_share and outcome_share say how much the input explains of
        what the other inputs leave open.
        """
        return self._state.hidden.copy()

    def by(
        self, data: sources.DataSource, column: str, level: float = 0.9
    ) -> pd.DataFrame:
        """Returns the effect within each group of a column.

        Args:
            data: The table that was passed to fit, in the same order.
            column: Column with a few values, such as a region.
            level: Share of cases in which each range should hold the truth.
        """
        state, frame = self._state, self._question.load(data)
        return _effect_reports.by_group(
            state.pulls, frame, column, _estimates.check_level(level)
        )

    def report(self, level: float = 0.9) -> str:
        """Explains the result in plain sentences."""
        level = _estimates.check_level(level)
        state = self._state
        return _effect_reports.explain(
            state.facts,
            state.estimates,
            state.chosen,
            state.pretend,
            state.hidden,
            level,
        )


def _usual(comparison: _scores.Comparison) -> float:
    """Returns the outcome expected without treatment in the rows measured."""
    chosen = np.ones(len(comparison.rows), dtype=bool)
    if comparison.treated_only:
        chosen = comparison.rows.treatment == 1
    return float(comparison.guesses.untreated[chosen].mean())


def _chances(first: _effect_methods.Round, two: bool) -> pd.DataFrame:
    """Counts rows of both groups in ten bands of the chance."""
    if not two:
        return pd.DataFrame(columns=["chance", "untreated", "treated"])
    edges = np.linspace(0, 1, 11)
    band = np.clip((first.chance * 10).astype(int), 0, 9)
    counts = [
        np.bincount(band[first.treatment == kind], minlength=10)
        for kind in (0, 1)
    ]
    return pd.DataFrame(
        {
            "chance": [
                f"{low:.0%} to {high:.0%}"
                for low, high in zip(edges[:-1], edges[1:])
            ],
            "untreated": counts[0],
            "treated": counts[1],
        }
    )
