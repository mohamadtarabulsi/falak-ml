# SPDX-License-Identifier: SUL-1.0
"""Gradient-boosted decomposition with per-series rolling model selection."""

from collections import abc
import dataclasses
import itertools
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _local_windows
from falak_ml.forecast import _mfles
from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation

_METRICS = ("smape", "mape", "mae", "mse", "rmse")


def _both_scales(*candidates):
    """Tries every candidate on the original and on the log scale."""
    return tuple(
        _mfles.Settings(multiplicative=logged, **settings)
        for logged in (False, True)
        for settings in candidates
    )


# Saved forecasts from before the search depended on the periods.
FIRST_GRID = _both_scales(
    {"changepoints": 0, "level_rate": 0, "rounds": 4},
    {},
    {"trend_rate": 0.2, "alpha": 0.7, "robust": True},
)


def _default_grid(periods):
    """Compares a slow, a fast and a robust level around a line."""
    line = {"changepoints": 0, "fourier_order": None, "level_after": 2}
    levels = (
        {**line, "alpha": 2 / (min(periods, default=12) + 1)},
        {**line, "trend_rate": 0.2, "alpha": 0.7},
        {**line, "robust": True},
    )
    if len(periods) > 1:
        # Several clean cycles, such as those of electricity, may need no level.
        steady = dict(line, level_after=0, level_rate=0, rounds=4)
        return _both_scales(steady, *levels)
    if periods:
        return _both_scales(*levels)
    # Without a season, a line on a log scale grows out of hand too often. A
    # break in the trend needs a long history.
    extra = {**line, "robust": True, "alpha": 0.7}, {"segment": 50}
    return tuple(_mfles.Settings(**fields) for fields in (*levels, *extra))


def _grid(config):
    """Freezes candidate settings in deterministic tie-breaking order."""
    fields = {field.name for field in dataclasses.fields(_mfles.Settings)}
    if (
        not isinstance(config, abc.Mapping)
        or not config
        or set(config) - fields
    ):
        raise ValueError("Expected a nonempty grid of MFLES settings")
    for values in config.values():
        if (
            not isinstance(values, abc.Sequence)
            or isinstance(values, str)
            or not values
        ):
            raise ValueError("Expected a nonempty sequence for each grid entry")
    return tuple(
        _mfles.Settings(**dict(zip(config, combination)))
        for combination in itertools.product(*config.values())
    )


def _score(actual, forecast, metric):
    """Scores in original units with scaled differences to avoid overflow."""
    if metric == "mape" and (actual == 0).any():
        raise ValueError("MAPE requires nonzero validation targets")
    if metric in ("smape", "mape"):
        scale = np.maximum(np.abs(actual), np.abs(forecast))
        scale[scale == 0] = 1
    else:
        scale = max(np.abs(actual).max(), np.abs(forecast).max()) or 1.0
    actual = actual / scale
    forecast = forecast / scale
    error = np.abs(forecast - actual)
    with np.errstate(over="ignore", divide="ignore"):
        if metric == "smape":
            total = np.abs(forecast) + np.abs(actual)
            total[total == 0] = 1
            return np.mean(2 * error / total)
        if metric == "mape":
            score = np.mean(error / np.abs(actual))
        elif metric == "mae":
            score = np.mean(error) * scale
        else:
            score = np.sqrt(np.mean(error**2)) * scale
            if metric == "mse":
                score = score**2
    if not np.isfinite(score):
        raise ValueError("MFLES validation score exceeds numeric range")
    return score


@dataclasses.dataclass(frozen=True)
class _Search:
    """Describes a rolling evaluation wholly inside a released history."""

    width: int | None
    windows: int
    stride: int | None
    metric: str


@dataclasses.dataclass(frozen=True)
class _Model(ForecasterBase):
    """Stores a reusable specification with no mutable state across origins."""

    periods: tuple[int, ...]
    grid: tuple[_mfles.Settings, ...]
    search: _Search | None = None

    def _rank(self, values, known, windows):
        """Scores each candidate for one series on every requested window."""
        results = []
        for candidate in self.grid:
            if candidate.multiplicative and values.min() <= 0:
                continue
            scores = []
            for cut, origin, stop in windows:
                predicted = _mfles.predict(
                    values[:cut], known[:stop], self.periods, candidate
                )
                scores.append(
                    _score(
                        values[origin:stop],
                        predicted[origin - cut :],
                        self.search.metric,
                    )
                )
            scale = max(scores) or 1.0
            mean = np.mean(np.asarray(scores) / scale) * scale
            results.append((candidate, float(mean)))
        if not results:
            raise ValueError("Multiplicative MFLES requires positive targets")
        return results

    def _select(self, panel, history, future):
        """Lists the scores of every series and marks the best candidate."""
        rows = []
        width = self.search.width
        if width is None:
            origin = future.attrs.get("forecast_origin", future["ds"].min())
            width = future.loc[future["ds"] >= origin, "ds"].nunique()
        groups = _local_windows.folds(
            history,
            panel,
            model="MFLES",
            minimum=4,
            width=width,
            windows=self.search.windows,
            stride=self.search.stride,
        )
        ranked = _per_series.each(
            panel, self._rank, panel.targets, panel.known, groups
        )
        for uid, results in zip(panel.keys["unique_id"].unique(), ranked):
            winner = np.argmin([score for _, score in results])
            for position, (candidate, score) in enumerate(results):
                rows.append((uid, candidate, score, position == winner))
        return rows

    def selection(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns inner validation scores for a released forecast window."""
        if self.search is None:
            raise ValueError("Use auto_mfles to compare configurations")
        panel = features.make_panel(history, future, freq, calendar=False)
        return pd.DataFrame(
            [
                {
                    "unique_id": uid,
                    "score": score,
                    "selected": selected,
                    **dataclasses.asdict(candidate),
                }
                for uid, candidate, score, selected in self._select(
                    panel, history, future
                )
            ]
        )

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits on released histories, including all rows before the bridge."""
        panel = features.make_panel(history, future, freq, calendar=False)
        settings = [self.grid[0]] * len(panel.targets)
        if self.search is not None:
            settings = [
                candidate
                for _, candidate, _, selected in self._select(
                    panel, history, future
                )
                if selected
            ]
        predictions = _per_series.each(
            panel,
            lambda y, x, chosen: _mfles.predict(y, x, self.periods, chosen),
            panel.targets,
            panel.known,
            settings,
        )
        panel.keys["prediction"] = np.asarray(predictions).ravel()
        return panel.keys.sort_index()


def mfles(
    periods: abc.Sequence[int] = (),
    *,
    rounds: int = 8,
    fourier_order: int | None = 3,
    changepoints: int = 6,
    trend_rate: float = 0.7,
    seasonal_rate: float = 0.8,
    exogenous_rate: float = 0.8,
    level_rate: float = 0.5,
    alpha: float = 0.3,
    multiplicative: bool = False,
    robust: bool = False,
    level_after: int = 0,
    segment: int = 3,
) -> _Model:
    """Creates a fixed MFLES specification for predict, backtest or run.

    Args:
        periods: Distinct cycle lengths in samples. A component is skipped
            until at least two cycles are present.
        rounds: Number of boosting passes, rotating through seasonal periods.
        fourier_order: Maximum harmonics per cycle up to its Nyquist frequency.
            None takes 5 below a period of 10, 10 below 70 and 15 from there.
        changepoints: Number of possible trend breaks to compare per round.
            Set to zero for a single line.
        trend_rate: Trend update weight in [0, 1]. Zero skips trend updates.
        seasonal_rate: Weight of each Fourier update.
        exogenous_rate: Weight of regressions on known covariates.
        level_rate: Weight of exponential smoothing updates.
        alpha: Smoothing coefficient in (0, 1].
        multiplicative: Fit in log space. Requires strictly positive history.
        robust: Use Huber loss and reweighting for outlying residuals.
        level_after: Extra passes per period, before all others, that leave
            the level alone. The seasons then fit first.
        segment: Fewest observations on each side of a trend break.

    Returns:
        A local forecaster that fits each history independently.
    """
    settings = _mfles.Settings(
        rounds=rounds,
        fourier_order=fourier_order,
        changepoints=changepoints,
        trend_rate=trend_rate,
        seasonal_rate=seasonal_rate,
        exogenous_rate=exogenous_rate,
        level_rate=level_rate,
        alpha=alpha,
        multiplicative=multiplicative,
        robust=robust,
        level_after=level_after,
        segment=segment,
    )
    return _Model(_mfles.cycles(periods), (settings,))


def auto_mfles(
    periods: abc.Sequence[int] = (),
    *,
    test_size: int | None = None,
    windows: int = 2,
    step: int | None = None,
    metric: str = "smape",
    config: abc.Mapping[str, abc.Sequence[Any]] | None = None,
) -> _Model:
    """Selects MFLES settings separately per series at each outer origin.

    Args:
        periods: Cycle lengths passed to mfles.
        test_size: Scored dates per inner window. Defaults to the requested
            forecast horizon, excluding any bridge for unpublished outcomes.
        windows: Number of validation origins inside each released history.
        step: Distance between inner origins. Defaults to test_size.
        metric: Minimize average window smape, mape, mae, mse or rmse.
        config: Grid of mfles keyword settings mapped to candidate sequences.
            By default compare a slow level, a fast level and a robust fit
            around a line, on a log scale too for strictly positive series.
            With several periods, also compare the line and the seasons alone.
            Without periods, compare a fast robust level and trend breaks
            instead of the log scale.

    Returns:
        A reusable model. Its selection method reports inner scores given a
        Panel.window obtained with include_releases=True.
    """
    if metric not in _METRICS:
        raise ValueError(f"Expected a metric in {_METRICS}")
    search = _Search(
        (
            None
            if test_size is None
            else _validation.positive(test_size, "test_size")
        ),
        _validation.positive(windows, "windows"),
        None if step is None else _validation.positive(step, "step"),
        metric,
    )
    periods = _mfles.cycles(periods)
    grid = _default_grid(periods) if config is None else _grid(config)
    return _Model(periods, grid, search)
