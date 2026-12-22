# SPDX-License-Identifier: SUL-1.0
"""Paired, rolling-origin sensitivity analysis of forecast inputs."""

from collections import abc
import dataclasses
import functools

import numpy as np
import pandas as pd

from falak_ml.forecast import _output
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import runner
from falak_ml.forecast import shapley_masks
from falak_ml.forecast.data import DataSource

_Lags = abc.Mapping[str, abc.Sequence[int]]
_Features = abc.Mapping[str, abc.Sequence[str]]


@dataclasses.dataclass(frozen=True, eq=False)
class Explanation:
    """Paired predictions and historical sensitivity by model, group and lead.

    Attributes:
        importance: Historical error and direction changes averaged over
            series and origins, giving every target equal weight per lead.
        backtest: Original and perturbed predictions, changes, errors and
            direction misses for each historical target and input group.
        future: Same paired predictions for the next horizon, without
            outcomes or errors. Empty unless live=True.
    """

    importance: pd.DataFrame
    backtest: pd.DataFrame
    future: pd.DataFrame


@dataclasses.dataclass(frozen=True)
class _Group:
    """One joint perturbation of selected lag positions or covariates."""

    name: str
    lags: tuple[int, ...] = ()
    features: tuple[str, ...] = ()

    def refit(
        self,
        model: abc.Callable,
        history: pd.DataFrame,
        future: pd.DataFrame,
        *,
        freq: str,
    ) -> pd.DataFrame:
        """Applies a single mask while retaining each donor's release time."""
        group = shapley_masks.Group(
            self.name,
            "lag" if self.lags else "feature",
            self.lags or self.features,
        )
        mask = shapley_masks.prepare([group], history)
        train, grid = mask.apply(history, future, subset=0)
        return model(train, grid, freq=freq)


def _entries(groups: _Lags | _Features | None) -> abc.Iterator:
    """Validates the shape and labels of a group mapping."""
    if groups is None:
        return
    if not isinstance(groups, abc.Mapping) or not groups:
        raise ValueError("Expected a nonempty mapping of input groups")
    for name, values in groups.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or name != name.strip()
            or not name.isprintable()
            or not isinstance(values, abc.Sequence)
            or isinstance(values, (str, bytes))
            or not values
        ):
            raise ValueError("Expected a group name and a nonempty sequence")
        yield name, values


def _groups(
    lags: _Lags | None, features: _Features | None, known: tuple[str, ...]
) -> list[_Group]:
    """Checks each perturbation before any model is fitted."""
    if lags is None and features is None:
        lags = {"latest": (1,)}
    groups = []
    for name, values in _entries(lags):
        offsets = [_validation.positive(value, "lag") for value in values]
        if len(offsets) != len(set(offsets)):
            raise ValueError(f"Duplicate lags in group {name!r}")
        groups.append(_Group(name, lags=tuple(sorted(offsets, reverse=True))))
    for name, values in _entries(features):
        if any(group.name == name for group in groups):
            raise ValueError(f"Duplicate group name {name!r}")
        if any(
            not isinstance(value, str) or value not in known for value in values
        ) or len(values) != len(set(values)):
            raise ValueError("Each group must list distinct known covariates")
        groups.append(_Group(name, features=tuple(values)))
    return groups


def _disagree(
    left: np.ndarray, right: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Compares up, down and flat against the unmodified last release."""
    return ((left > reference) != (right > reference)) | (
        (left < reference) != (right < reference)
    )


def _pair(
    frame: pd.DataFrame,
    names: dict[str, str],
    labels: dict[str, str],
) -> pd.DataFrame:
    """Matches both runs even when multiple origins cover the same dates."""
    keys = ["model", "unique_id", "origin", "ds", "horizon"]
    rows = frame.assign(group=frame["model"].map(labels))
    rows["model"] = rows["model"].map(names)
    original = rows.loc[rows["group"].isna(), keys + ["prediction"]]
    changed = rows[rows["group"].notna()].rename(
        columns={"prediction": "perturbed"}
    )
    pairs = changed.merge(original, on=keys, how="left", validate="m:1")
    baseline = pairs["prediction"].to_numpy()
    perturbed = pairs["perturbed"].to_numpy()
    reference = pairs["reference"].to_numpy()
    pairs["change"] = perturbed - baseline
    pairs["direction_changed"] = _disagree(perturbed, baseline, reference)
    if "actual" in pairs:
        actual = pairs["actual"].to_numpy()
        pairs["absolute_error"] = np.abs(baseline - actual)
        pairs["perturbed_absolute_error"] = np.abs(perturbed - actual)
        pairs["missed"] = _disagree(baseline, actual, reference)
        pairs["perturbed_missed"] = _disagree(perturbed, actual, reference)
    return pairs


def _summarize(pairs: pd.DataFrame) -> pd.DataFrame:
    """Aggregates matched targets without pooling different lead times."""
    grouped = pairs.assign(abs_change=pairs["change"].abs()).groupby(
        ["model", "group", "horizon"], sort=False, as_index=False
    )
    summary = grouped.agg(
        n=("actual", "size"),
        mae=("absolute_error", "mean"),
        perturbed_mae=("perturbed_absolute_error", "mean"),
        miss_rate=("missed", "mean"),
        perturbed_miss_rate=("perturbed_missed", "mean"),
        mean_abs_change=("abs_change", "mean"),
        direction_flip_rate=("direction_changed", "mean"),
    )
    if not np.isfinite(summary.select_dtypes(include="number")).all().all():
        raise ValueError("Sensitivity summary exceeded numeric range")
    summary["delta_mae"] = summary["perturbed_mae"] - summary["mae"]
    summary["delta_miss_rate"] = (
        summary["perturbed_miss_rate"] - summary["miss_rate"]
    )
    return summary


def explain(
    data: DataSource,
    models: Forecasters,
    *,
    horizon: int,
    windows: int,
    lag_groups: _Lags | None = None,
    feature_groups: _Features | None = None,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    max_history: int | None = None,
    live: bool = False,
) -> Explanation:
    """Measures how forecasts and held-out errors change after refitting.

    Each origin uses the same publication cutoff for all runs. Changes are
    perturbed minus original. Positive error deltas indicate that changing
    the group harmed accuracy. Bridge and future inputs stay fixed.

    Args:
        data: Regular panel or path accepted by forecast.backtest.
        models: Named forecasters that fit afresh. Fix their random seeds.
        horizon: Number of scored periods at each origin.
        windows: Historical origins ending at the last complete horizon.
        lag_groups: Group names mapped to target lags, counted backward from
            the latest released training row (lag 1). Each selected value
            takes the preceding unselected value of its own series. If both
            maps are omitted, measure just the latest observation.
        feature_groups: Names mapped to lists of known covariates to delay
            by one period in training only, keeping the first row unchanged.
        step: Distance between historical origins. Defaults to horizon.
        freq: Shared regular pandas frequency.
        known: Numeric covariates with known_at strictly before each origin.
        max_history: Maximum number of released periods to retain per series.
        live: Also explain the next horizon. Supply future rows if using known.

    Returns:
        Matched historical and optional future forecasts, plus group scores.

    Raises:
        ValueError: For invalid inputs or insufficient released history.
    """
    if not isinstance(live, bool):
        raise ValueError("live must be a boolean")
    windows = _validation.positive(windows, "windows")
    prepared = panel.prepare(data, freq=freq, known=known)
    groups = _groups(lag_groups, feature_groups, prepared.known)
    variants = {}
    names = {}
    labels = {}
    for index, (name, model) in enumerate(_output.lineup(models).items()):
        key = f"original_{index}"
        names[key] = name
        variants[key] = model
        for number, group in enumerate(groups):
            key = f"modified_{index}_{number}"
            names[key] = name
            labels[key] = group.name
            variants[key] = functools.partial(group.refit, model)
    past, future = runner.evaluate(
        prepared,
        variants,
        horizon=horizon,
        windows=windows,
        step=step,
        max_history=max_history,
        level=None,
        calibration_window=None,
        ensemble=False,
        select=False,
        live=live,
    )
    try:
        with np.errstate(over="raise", invalid="raise"):
            history = _pair(past, names, labels)
            return Explanation(
                _summarize(history), history, _pair(future, names, labels)
            )
    except FloatingPointError as error:
        raise ValueError("Forecast changes exceeded numeric range") from error
