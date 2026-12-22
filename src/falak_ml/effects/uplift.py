# SPDX-License-Identifier: SUL-1.0
"""Predicts for whom a treatment changes the most."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _effect_reports
from falak_ml.effects import _estimates
from falak_ml.effects import _learners
from falak_ml.effects import _nuisances
from falak_ml.effects import _reading
from falak_ml.effects import _uplift_fit
from falak_ml.effects import _uplift_learners
from falak_ml.effects import _uplift_reports
from falak_ml.forecast import _saved
from falak_ml.forecast import _validation
from falak_ml.forecast import data as sources
from falak_ml.tables import _columns
from falak_ml.tables import _encoding


@dataclasses.dataclass(frozen=True, eq=False)
class _State:
    """Everything a fitted predictor needs, replaced as a whole."""

    table: _reading.Reading
    encoder: _encoding.Encoder
    models: dict[str, object]
    weights: dict[str, float]
    scored: _uplift_reports.Scored
    failures: dict[str, str]


class UpliftPredictor(_saved.Saved):
    """Compares models of the effect per row and ranks whom to treat.

    Each model is scored on rows it was not trained on. The effect of a row
    can never be seen, since it was either treated or not. The scores use a
    stand-in that is noisy for one row and right on average.
    """

    check_task = "effects"

    def __init__(
        self,
        treatment: str,
        outcome: str,
        *,
        random: bool = False,
        share: float | str | None = None,
        cost: float = 0.0,
        goal: str = "raise",
        treated=None,
        positive=None,
        group: str | None = None,
        roles: abc.Mapping[str, str] | None = None,
    ):
        """Names what was done and what it may have changed.

        Args:
            treatment: Column with two values, such as yes and no.
            outcome: Column that may have changed, as a number or two values.
            random: Whether chance alone decided who was treated.
            share: Known chance of treatment, as a number or a column.
            cost: Cost of treating one row, in units of the outcome. Rows
                are worth treating if they improve by more.
            goal: "raise" if a larger outcome is better, or "lower" for
                outcomes such as leaving.
            treated: Treatment value that means yes, if it isn't obvious.
            positive: Outcome value that means yes, if it isn't obvious.
            group: Column whose rows belong together, such as a customer.
            roles: How to read chosen inputs instead of detecting it.
        """
        if goal not in ("raise", "lower"):
            raise ValueError('Expected goal="raise" or goal="lower"')
        self._sign = 1.0 if goal == "raise" else -1.0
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
        self._cost = float(cost)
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
        n_jobs: int | None = -1,
    ) -> "UpliftPredictor":
        """Trains each model on several splits and keeps the best.

        Args:
            data: Table or file with one row per case.
            models: Names from effects.models(), or a mapping of names to
                your own models. A model needs fit(inputs, treated, outcome)
                and predict(inputs), which returns the change per row.
            learners: Named pairs of scikit-learn models that predict the
                outcome and who gets treated, instead of the default ones.
            folds: Parts that take turns as rows the models haven't seen.
            n_jobs: Folds to train at once, or -1 for one per processor.

        Returns:
            This predictor. A failed fit keeps the previous one.
        """
        folds = _validation.positive(folds, "folds")
        table = _reading.read(self._question, data, self._random)
        rows = dataclasses.replace(
            table.rows, outcome=self._sign * table.rows.outcome
        )
        if not rows.two:
            raise ValueError(
                f"{table.treatment.name!r} holds amounts. UpliftPredictor "
                "needs two values, such as a discount of 0 and of 10. Use "
                "EffectEstimator for amounts."
            )
        if not rows.columns:
            raise ValueError("Expected at least one input that varies")
        lineup = _uplift_learners.lineup(models)
        pairs = _learners.lineup(learners)
        held, guesses = _uplift_fit.compare(
            rows, table.share, pairs, lineup, folds, n_jobs
        )
        scored = _uplift_reports.score(held, rows, self._cost)
        weights = _uplift_fit.final_weights(held, scored.used)
        encoder = _encoding.Encoder(rows.columns).fit(rows.frame)
        taught = _uplift_fit.lesson(rows, encoder, guesses, table.share)
        fresh = _uplift_learners.lineup(models)
        fitted = {name: fresh[name].fit(taught) for name in weights}
        light = dataclasses.replace(table, rows=_without_rows(rows))
        self._fit = _State(
            light, encoder, fitted, weights, scored, held.failures
        )
        return self

    def predict(self, data: sources.DataSource) -> pd.Series:
        """Returns the expected change of the outcome if a row is treated."""
        state = self._state
        frame = _columns.convert(sources.read_data(data))
        used = [
            item.name
            for item in state.encoder.columns
            if item.role != "ignored"
        ]
        missing = [name for name in used if name not in frame]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        inputs = state.encoder.transform(frame)
        found = sum(
            weight * state.models[name].predict(inputs)
            for name, weight in state.weights.items()
        )
        index = data.index if isinstance(data, pd.DataFrame) else None
        return pd.Series(
            self._sign * found, index=index, name="expected_change"
        )

    def rank(self, data: sources.DataSource) -> pd.DataFrame:
        """Orders rows by how much they improve and marks whom to treat.

        Returns:
            The rows with the columns expected_change and treat, best first.
        """
        frame = sources.read_data(data)
        change = self.predict(frame)
        better = self._sign * change
        order = np.argsort(-better.to_numpy(), kind="stable")
        table = frame.assign(expected_change=change, treat=better > self._cost)
        return table.iloc[order]

    def leaderboard(self, level: float = 0.9) -> pd.DataFrame:
        """Ranks models by how well they predict the effect in unseen rows.

        gain says how much closer a model comes than one effect for all, in
        squared units of the outcome. ranking is the extra gain per row
        from treating the best rows first instead of random ones, averaged
        over all shares, also called the Qini coefficient.
        """
        return _uplift_reports.board(
            self._state.scored, _estimates.check_level(level)
        )

    def curve(self, level: float = 0.9) -> pd.DataFrame:
        """Shows what treating the best tenth, fifth and so on brings.

        effect is the improvement per row of the whole table, treated or
        not. extra is what the ranking adds over treating the same share at
        random. With goal="lower", an improvement is a decrease.
        """
        return _uplift_reports.curve(
            self._state.scored, _estimates.check_level(level)
        )

    def policies(self, level: float = 0.9) -> pd.DataFrame:
        """Compares treating nobody, everyone, random rows and chosen rows.

        value is the improvement per row of the whole table after costs,
        measured on rows that the models had not seen.
        """
        return _uplift_reports.policies(
            self._state.scored, _estimates.check_level(level)
        )

    def by(
        self, data: sources.DataSource, column: str, level: float = 0.9
    ) -> pd.DataFrame:
        """Returns the measured effect within each group of a column.

        Args:
            data: The table that was passed to fit, in the same order.
            column: Column with a few values, such as a region.
            level: Share of cases in which each range should hold the truth.
        """
        state = self._state
        pulls = pd.DataFrame(
            {
                "row": state.table.kept[state.scored.kept],
                "pull": self._sign * state.scored.pulls,
            }
        )
        return _effect_reports.by_group(
            pulls,
            self._question.load(data),
            column,
            _estimates.check_level(level),
        )

    def report(self, level: float = 0.9) -> str:
        """Explains the result in plain sentences."""
        state = self._state
        return _uplift_reports.explain(
            state.table,
            state.scored,
            state.failures,
            self._random,
            self._sign,
            _estimates.check_level(level),
        )


def _without_rows(rows: _nuisances.Rows) -> _nuisances.Rows:
    """Drops the training rows, which a saved file should not hold."""
    return rows.take(np.arange(0))
