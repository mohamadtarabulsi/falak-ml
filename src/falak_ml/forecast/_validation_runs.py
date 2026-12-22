# SPDX-License-Identifier: SUL-1.0
"""Backtest the candidates of a predictor, slow ones side by side."""

import time

import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _local_backtest
from falak_ml.forecast import _model_costs
from falak_ml.forecast import _origins
from falak_ml.forecast import _progress
from falak_ml.forecast import _recipe_inputs
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _side_by_side
from falak_ml.forecast import staggered
from falak_ml.forecast import trial_log
from falak_ml.forecast._predictor_local import training_inputs
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.regression import _Regression


class Runs:
    """Backtests of one history, in the order in which they were started."""

    def __init__(self, config, history, windows, step, cutoffs, refit):
        self._config = config
        self._history = history
        self._schedule = dict(windows=windows, step=step, cutoffs=cutoffs)
        self._refit = refit
        self._started = {}
        self._ahead = None

    def _plan(self, model) -> _side_by_side.Plan:
        config, dates = self._config, self._schedule
        if isinstance(model, (_Regression, _Neural)):
            return staggered.plan(
                self._history,
                model,
                config.horizon,
                refit=self._refit,
                **config.features(),
                **dates | {"windows": _origins.windows(*dates.values())},
            )
        return _local_backtest.plan(
            self._history,
            model,
            horizon=config.horizon,
            freq=config.freq,
            **training_inputs(config),
            inputs=_recipe_inputs.select(model, config),
            **dates,
        )

    def start(self, lineup: dict) -> None:
        """Gives the slow candidates to other processes, if that pays off."""
        rows = len(self._history)
        if self._started or _side_by_side.processes() < 2:
            return
        plans, calls, total = {}, [], 0.0
        for name, model in lineup.items():
            seconds = _model_costs.one_date(model, rows, self._config.horizon)
            if seconds:
                start = time.perf_counter()
                plan = self._plan(model)
                plans[name] = plan, len(calls), time.perf_counter() - start
                calls += plan.calls
                total += seconds * (plan.dates or len(plan.calls))
        self.close()
        self._ahead = _side_by_side.ahead(calls, total)
        if self._ahead is not None:
            self._started = plans

    def take(self, name: str, model) -> tuple[pd.DataFrame, float]:
        """Returns a candidate's rows and the seconds of work behind them."""
        start = time.perf_counter()
        if name not in self._started:
            rows = self._plan(model).run()
            return rows, time.perf_counter() - start
        plan, first, seconds = self._started.pop(name)
        results = []
        for index in range(first, first + len(plan.calls)):
            result, spent = self._ahead.take(index)
            results.append(result)
            seconds += spent
        start = time.perf_counter()
        return plan.finish(results), seconds + time.perf_counter() - start

    def score(
        self, lineup: dict, timings=None, stage: str = "validation_seconds"
    ) -> pd.DataFrame:
        """Returns the forecasts of all candidates next to the outcomes.

        Args:
            lineup: Recipes by name.
            timings: Receives the seconds of work of each candidate.
            stage: Entry of timings to fill.
        """
        self.start(lineup)
        frames = []
        for name, model in _progress.each(lineup, stage):
            predicted, seconds = errors.named(name, self.take)(name, model)
            if timings is not None:
                # A model that was tried with two targets spent both times.
                spent = timings.setdefault(name, {})
                spent[stage] = spent.get(stage, 0) + seconds
            frames.append(predicted.assign(model=name))
        rows = pd.concat(frames, ignore_index=True)
        if isinstance(self._schedule["cutoffs"], _origins.Requests):
            # Some series ended before the last lead, which has no outcome.
            rows = rows.dropna(subset="actual", ignore_index=True)
        rows = _short_gaps.scored(rows, self._history)
        config = self._config
        options = config.features() | {"horizon": config.horizon}
        # A calendar grows with the data without changing what was tried.
        options.pop("freq")
        trial_log.record("predictor", lineup, self._history, rows, **options)
        return rows

    def close(self) -> None:
        """Stops work on candidates that nobody asked for."""
        if self._ahead is not None:
            self._ahead.close()
            self._ahead = None
        self._started = {}
