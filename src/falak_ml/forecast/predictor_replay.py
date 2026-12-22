# SPDX-License-Identifier: SUL-1.0
"""Replay frozen predictor candidates and compare on fresh observations."""

# The frozen configuration and integer ensemble votes belong to Predictor.
# pylint: disable=protected-access

import collections
from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _origins
from falak_ml.forecast import _row_loss
from falak_ml.forecast import _predictor_selection as selection
from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _calendar, _normalize, _timestamps
from falak_ml.forecast.predictor import Predictor

_KEYS = ["unique_id", "ds"]
_METRICS = ("mae", "rmse", "wape", "smape", "direction_accuracy", "miss_rate")


def _observed(predictor, data, ids):
    """Checks the complete continuation before evaluating any forecasts."""
    source = read_data(data).reset_index(drop=True)
    observed = _normalize(source, ())
    if observed["y"].isna().any():
        raise ValueError("Expected observed targets throughout the replay")
    source[observed.columns] = observed
    source.sort_values(["ds", "unique_id"], inplace=True, ignore_index=True)
    length = len(source) // len(ids)
    dates = _calendar(predictor.origin, length + 1, predictor._config.freq)
    expected = pd.MultiIndex.from_product((dates[:-1], ids))
    keys = pd.MultiIndex.from_frame(source[["ds", "unique_id"]])
    if not keys.equals(expected):
        raise ValueError(
            "Expected every fitted ID and consecutive dates starting at "
            f"predictor.origin ({predictor.origin})"
        )
    if "available_at" in source:
        source["available_at"] = _timestamps(source["available_at"])
        if (source["available_at"] < source["ds"]).any():
            raise ValueError("available_at precedes ds")
    else:
        releases = dates[1:] - pd.Timedelta(1, unit="ns")
        source["available_at"] = releases.repeat(len(ids))
    return source, dates[:-1]


def _offsets(dates, ids, horizon, windows, step, cutoffs):
    """Returns increasing positions of complete, shared forecast origins."""
    last = len(dates) - horizon
    if last < 0:
        raise ValueError("Expected enough observations for a full horizon")
    if cutoffs is not None:
        _origins.windows(windows, step, cutoffs)
        pairs = _origins._pairs(cutoffs, ids)
        chosen = pairs.get_level_values("origin").unique().sort_values()
        grid = pd.MultiIndex.from_product((ids, chosen))
        if (
            pairs.has_duplicates
            or len(pairs) != len(grid)
            or not pairs.isin(grid).all()
        ):
            raise ValueError(
                "Expected distinct cutoffs shared across fitted IDs"
            )
        indices = dates.get_indexer(chosen)
        if indices.min() < 0 or indices.max() > last:
            raise ValueError(
                "Expected a complete replay horizon at each cutoff"
            )
        return indices
    stride = horizon if step is None else _validation.positive(step, "step")
    available = last // stride + 1
    count = (
        available
        if windows is None
        else _validation.positive(windows, "windows")
    )
    if count > available:
        raise ValueError("Not enough observations for windows and step")
    return range(last - (count - 1) * stride, last + 1, stride)


def _copy_selected(predictor, names):
    """Copies only required members, sharing the read-only validation rows."""
    state = selection.select(predictor._state, names)
    members = {name: predictor.get_model(name) for name in state.members}
    return dataclasses.replace(state, members=members)


def _forecast(state, observed, names, known, seconds):
    """Runs each required candidate once and attaches outcomes by key."""
    future = None
    if known:
        # A lead-specific schema permits absent features on inactive leads.
        columns = [*_KEYS, *known, "known_at"]
        future = observed[[key for key in columns if key in observed]]
    forecasts = selection.forecast(state, future, names, seconds)
    actuals = observed[[*_KEYS, "y", "available_at"]].rename(
        columns={"y": "actual"}
    )
    return forecasts.merge(actuals, on=_KEYS, validate="m:1")


def replay_predictor(
    predictor: Predictor,
    data: DataSource,
    *,
    models: abc.Sequence[str] | str | None = None,
    windows: int | None = None,
    step: int | None = None,
    cutoffs: _origins.Cutoffs | None = None,
) -> pd.DataFrame:
    """Replays a fitted predictor across later forecast origins.

    Each origin sees only earlier, published observations. The replay updates
    private copies of the lag states and keeps the estimators and votes fixed.

    Args:
        predictor: Fitted or restored predictor.
        data: Contiguous observations for all fitted IDs from predictor.origin,
            with the input columns used in training. Omitted available_at
            defaults to one nanosecond before the next period.
        models: Candidate names or "ensemble". Defaults to all.
        windows: Number of most recent windows. Defaults to all complete
            windows at the requested stride, aligned to the final date.
        step: Distance in periods between origins. Defaults to the horizon.
        cutoffs: Explicit dates or complete unique_id, origin pairs, instead
            of windows and step. Each origin is the first forecast date.

    Returns:
        One row per model, ID, origin and horizon, including prediction,
        reference, actual and available_at.

    Raises:
        ValueError: For invalid schedules, incomplete data, missing features
            or a required observation still unpublished at the next origin.
    """
    return _replay(predictor, data, models, (windows, step, cutoffs))


def _replay(predictor, data, models, schedule, seconds=None):
    """Forecasts each window and adds up the time that each model took."""
    names = selection.names(predictor._state, models)
    ids = predictor.make_future_dataframe()["unique_id"].unique()
    observed, dates = _observed(predictor, data, ids)
    config = predictor._config
    offsets = _offsets(dates, ids, config.horizon, *schedule)
    state = _copy_selected(predictor, names)
    start = 0
    results = []
    for offset in offsets:
        stop = offset * len(ids)
        if start < stop:
            updates = observed.iloc[start:stop]
            short = state.short
            if short is not None:
                updates, short = short.advance(updates)
            # Local and neural members return a new state from update.
            members = {
                name: member.update(updates)
                for name, member in state.members.items()
            }
            state = dataclasses.replace(state, members=members, short=short)
        end = stop + config.horizon * len(ids)
        block = observed.iloc[stop:end]
        results.append(_forecast(state, block, names, config.known, seconds))
        # With overlap, advance only to the next origin, never the horizon end.
        start = stop
    return pd.concat(results, ignore_index=True)


_FIELDS = (
    "n",
    *_METRICS,
    *_row_loss.NAMES,
    "bias",
    "n_misses",
    "loss",
    "score",
)


def _metrics(extra_metrics, sort_by, ascending):
    """Checks custom score names and ordering before replay starts."""
    if extra_metrics is None:
        extra_metrics = {}
    if not isinstance(extra_metrics, abc.Mapping):
        raise ValueError("Expected an extra_metrics mapping")
    for name, metric in extra_metrics.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name in (*_FIELDS, "model")
            or not callable(metric)
        ):
            raise ValueError("Use new metric names and callable functions")
    options = (*_METRICS, *extra_metrics)
    if sort_by is not None and (
        not isinstance(sort_by, str) or sort_by not in options
    ):
        raise ValueError(f"Expected sort_by from {options}")
    if ascending is not None and (
        sort_by is None or not isinstance(ascending, bool)
    ):
        raise ValueError("ascending requires a boolean and an explicit sort_by")
    return dict(extra_metrics)


def _validated(predictor, names, metrics):
    """Scores the validation rows. There are none after fit_single."""
    rows = predictor.validation_predictions()
    if rows.empty:
        return pd.DataFrame(index=pd.Index(names, name="model"))
    return _board(
        predictor._config.objective,
        rows[rows["model"].isin(names)],
        "validation_",
        metrics,
    )


def _board(objective, rows, prefix, metrics):
    """Retains the fitted objective and adds common point metrics."""
    board = objective.leaderboard(rows).set_index("model")
    if objective.balanced is None:
        extra = scoring.scores(
            rows,
            direction=True,
            smape=True,
            horizon_weight=objective.horizon_weight,
        ).set_index("model")
        board = board.join(extra[extra.columns.difference(board.columns)])
    board = board[[key for key in _FIELDS if key in board]].copy()
    if metrics:
        groups = rows.groupby("model", sort=False)
        for name, metric in metrics.items():
            board[name] = [
                _row_loss.mean(
                    groups.get_group(model),
                    objective.horizon_weight,
                    name,
                    metric,
                )
                for model in board.index
            ]
    return board.add_prefix(prefix)


def _sorted(report, prefix, metric, ascending):
    """Lists the best model first, if there are scores at all."""
    if prefix + metric not in report:
        raise ValueError(
            f"sort_by={metric!r} needs validation scores, and fit_single"
            " makes none. Pass data with later dates or leave out sort_by"
        )
    return report.sort_values(
        prefix + metric, ascending=ascending, kind="stable"
    )


def _described(report, predictor, seconds):
    """Adds settings and times. The ensemble has to run all its members."""
    summary = predictor.fit_summary().set_index("model")
    fields = ["estimator", "strategy", "weight"]
    fields.extend(name for name in summary if name.endswith("_seconds"))
    report = report.join(summary[fields])
    if seconds:
        votes = predictor._state.counts
        seconds["ensemble"] = sum(seconds[name] for name in votes)
        report = report.join(pd.Series(seconds, name="test_seconds"))
    return report


def predictor_leaderboard(
    predictor: Predictor,
    data: DataSource | None = None,
    *,
    models: abc.Sequence[str] | str | None = None,
    windows: int | None = None,
    step: int | None = None,
    cutoffs: _origins.Cutoffs | None = None,
    sort_by: str | None = None,
    extra_info: bool = False,
    extra_metrics: abc.Mapping[str, _row_loss.Loss] | None = None,
    ascending: bool | None = None,
) -> pd.DataFrame:
    """Compares original validation results and optional fresh replay scores.

    Args:
        predictor: Fitted or restored predictor.
        data: Fresh observations as in replay_predictor. When omitted, shows
            only the original validation results.
        models: Candidate names or "ensemble". Defaults to all.
        windows: Most recent replay windows to include.
        step: Periods between replay origins.
        cutoffs: Explicit replay origins instead of windows and step.
        sort_by: Defaults to the fitted objective. Alternatively pass "mae",
            "rmse", "wape", "smape", "miss_rate", "direction_accuracy" or a
            custom metric name.
        extra_info: Include estimator, strategy, blend weights and fit times,
            and with data the seconds that each model needed to forecast it.
        extra_metrics: New names mapped to functions taking one model's
            forecast rows and returning one finite score per row. The rows
            include leads with zero weight, for functions that add up errors
            over a window. Each result is a weighted mean without them.
        ascending: Override sort_by order. Defaults to smallest first except
            for direction_accuracy.

    Returns:
        Validation and optional test scores side by side. Sorts on test
        results when supplied, best first. Each origin and lead contributes
        separately, including overlapping forecast windows. The predictor's
        horizon weights apply to both sets of scores.
    """
    if not isinstance(extra_info, bool):
        raise ValueError("extra_info must be a boolean")
    metrics = _metrics(extra_metrics, sort_by, ascending)
    if ascending is None:
        ascending = sort_by != "direction_accuracy"
    names = selection.names(predictor._state, models)
    validation = _validated(predictor, names, metrics)
    report = validation
    prefix = "validation_"
    schedule = windows, step, cutoffs
    seconds = collections.Counter()
    if data is not None:
        fresh = _replay(predictor, data, names, schedule, seconds)
        prefix = "test_"
        objective = predictor._config.objective
        report = _board(objective, fresh, prefix, metrics).join(validation)
    elif any(option is not None for option in schedule):
        raise ValueError("Replay windows require fresh observations")
    if extra_info:
        report = _described(report, predictor, seconds)
    if sort_by is not None:
        report = _sorted(report, prefix, sort_by, ascending)
    return report.reset_index()
