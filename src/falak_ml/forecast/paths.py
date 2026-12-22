# SPDX-License-Identifier: SUL-1.0
"""Simulates future paths from complete, released forecast error vectors."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast import runner
from falak_ml.forecast import scoring

_KEYS = ["unique_id", "horizon"]
_COLUMNS = ["unique_id", "ds", "model", "origin", "horizon"]


def _selected(
    frame: pd.DataFrame, model: str, *, history: bool
) -> pd.DataFrame:
    """Selects and orders forecasts by series, origin and lead."""
    scoring.check_times(frame, history=history)
    rows = frame[frame["model"].eq(model)].sort_values(
        ["unique_id", "origin", "horizon"], ignore_index=True
    )
    if rows.empty:
        raise ValueError(f"Expected model {model!r} in backtest and future")
    groups = rows.groupby(["unique_id", "origin"], sort=False)
    if (
        not groups["ds"].is_monotonic_increasing.all()
        or rows.duplicated(["unique_id", "origin", "ds"]).any()
    ):
        raise ValueError("Dates must increase with forecast horizon")
    if not history and not rows["horizon"].eq(groups.cumcount() + 1).all():
        raise ValueError("Expected consecutive future horizons from one")
    return rows


def _frames(
    result: runner.Run, model: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Selects a named model and checks lead ordering and release metadata."""
    if not isinstance(result, runner.Run):
        raise TypeError("Expected a Run from forecast.run")
    if not isinstance(model, str):
        raise ValueError("Expected a model name")
    past = _selected(result.backtest, model, history=True)
    future = _selected(result.future, model, history=False)
    target = ["unique_id", "ds"]
    releases = past[[*target, "available_at"]].drop_duplicates()
    if releases.duplicated(target).any():
        raise ValueError("Conflicting release times for the same target")
    return past, future


def _vectors(past: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Matches entire origins, excluding any partially released vectors."""
    if future["origin"].nunique() != 1:
        raise ValueError("Expected one shared future origin per sampling group")
    if (
        future.groupby("horizon")["ds"].nunique().gt(1).any()
        or future.groupby("unique_id").size().nunique() != 1
    ):
        raise ValueError("Joint sampling requires aligned future dates")
    cutoff = future["origin"].iat[0]
    rows = past[past["available_at"] < cutoff]
    if rows.groupby(["origin", "horizon"])["ds"].nunique().gt(1).any():
        raise ValueError("Joint sampling requires aligned historical dates")
    target = ["unique_id", "ds"]
    truths = rows[[*target, "actual"]].drop_duplicates()
    if truths.duplicated(target).any():
        raise ValueError("Conflicting actuals for the same target")
    actual = _arrays.numeric(rows["actual"].to_numpy(), (len(rows),), "actual")
    point = _arrays.numeric(
        rows["prediction"].to_numpy(), (len(rows),), "prediction"
    )
    matrix = rows.assign(error=actual - point).pivot(
        index="origin", columns=_KEYS, values="error"
    )
    required = pd.MultiIndex.from_frame(future[_KEYS])
    complete = matrix.reindex(columns=required).dropna().sort_index()
    if len(complete) < 2:
        raise ValueError("Need at least two complete released forecast origins")
    return complete


def _simulate(
    past: pd.DataFrame,
    future: pd.DataFrame,
    rng: np.random.Generator,
    count: int,
    levels: np.ndarray | None,
) -> pd.DataFrame:
    """Resamples whole historical origins and translates point predictions."""
    with np.errstate(over="raise", invalid="raise"):
        vectors = _vectors(past, future)
        indices = rng.integers(len(vectors), size=count)
        baseline = _arrays.numeric(
            future["prediction"].to_numpy(), (len(future),), "prediction"
        )
        values = baseline + vectors.to_numpy()[indices]
        if levels is not None:
            values = np.quantile(values, levels, axis=0)
    positions = np.repeat(np.arange(len(future)), len(values))
    columns = [*_COLUMNS, "reference"] if "reference" in future else _COLUMNS
    output = future[columns].iloc[positions].reset_index(drop=True)
    output["n_origins"] = len(vectors)
    if levels is None:
        output["sample"] = np.tile(np.arange(count), len(future))
        output["source_origin"] = np.tile(vectors.index[indices], len(future))
    else:
        output["quantile"] = np.tile(levels, len(future))
    output["prediction"] = values.T.ravel()
    return output


def paths(
    result: runner.Run,
    *,
    model: str,
    num_samples: int = 1000,
    seed: int = 0,
    quantiles: abc.Sequence[float] | None = None,
    joint: bool = True,
) -> pd.DataFrame:
    """Draws future paths by resampling entire historical error vectors.

    Each draw adds actual minus prediction from one historical origin to
    the model's future point forecasts. Only origins with every requested
    outcome released strictly before the future origin are eligible. No
    residuals are centered, clipped or assumed independent across leads.

    Args:
        result: Run containing historical and future forecasts.
        model: Name appearing in both frames, such as "auto".
        num_samples: Number of draws with replacement, at least two.
        seed: Nonnegative integer for a local random generator.
        quantiles: Distinct probabilities in (0, 1) for marginal quantiles
            of the simulated draws. None returns all sample paths.
        joint: Use one historical origin for all series in each draw.
            False samples origins separately for each series and permits
            different future dates or release cutoffs across series.

    Returns:
        A DataFrame with unique_id, ds, model, origin, horizon, n_origins
        (eligible historical origins), zero-based sample, source_origin
        and prediction. With quantiles, quantile replaces sample and
        source_origin. Quantiles use linear interpolation.

    Raises:
        TypeError: If result is not a Run or joint is not boolean.
        ValueError: Invalid options or forecasts, fewer than two eligible
            origins in a sampling group, or numeric overflow.
    """
    if not isinstance(joint, bool):
        raise TypeError("Expected a boolean for joint")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("Expected a nonnegative integer seed")
    count = _validation.positive(num_samples, "num_samples")
    if count < 2:
        raise ValueError("num_samples must be at least two")
    levels = _validation.levels(quantiles)
    rng = np.random.default_rng(int(seed))
    past, future = _frames(result, model)
    try:
        if joint:
            past = past[past["unique_id"].isin(future["unique_id"])]
            return _simulate(past, future, rng, count, levels)
        history = past.groupby("unique_id")
        samples = []
        for name, rows in future.groupby("unique_id"):
            if name not in history.groups:
                raise ValueError(f"No historical forecasts for series {name!r}")
            samples.append(
                _simulate(history.get_group(name), rows, rng, count, levels)
            )
        return pd.concat(samples, ignore_index=True)
    except FloatingPointError as error:
        raise ValueError("Simulated paths exceed float64 range") from error
