# SPDX-License-Identifier: SUL-1.0
"""Combine and assess aligned paths across series and forecast horizons."""

from collections import abc
import datetime
import numbers

import numpy as np
import pandas as pd
from scipy.spatial import distance

from falak_ml.forecast import _distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import kalman_system
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.distribution import _matrix
from falak_ml.forecast.distribution import _models
from falak_ml.forecast.scoring import _values


def _grid(dates):
    """Requires an aligned panel with one value and release per target."""
    size = np.prod(
        [dates[key].nunique() for key in ("unique_id", "origin", "horizon")]
    )
    if len(dates) != size:
        raise ValueError("Expected a complete series, origin and horizon grid")
    timeline = dates[["origin", "horizon", "ds"]].drop_duplicates()
    if (
        timeline.duplicated(["origin", "horizon"]).any()
        or (
            timeline.groupby("origin").ds.diff() <= np.timedelta64(0, "ns")
        ).any()
    ):
        raise ValueError(
            "Expected aligned, increasing dates within each origin"
        )
    for field in ("actual", "reference"):
        if field in dates:
            _values(dates, field)
    if "actual" in dates:
        keys = ["unique_id", "ds"]
        truth = dates[[*keys, "actual", "available_at"]].drop_duplicates()
        if truth.duplicated(keys).any():
            raise ValueError("Inconsistent actual or release for a target")


def _draws(frame, *, history=False):
    """Checks sample order, grid alignment and common metadata across models."""
    if not isinstance(frame, pd.DataFrame) or "quantile" in frame:
        raise ValueError("Expected sample paths")
    observed = history or "actual" in frame or "available_at" in frame
    grid = None
    draws = {}
    for rows in _models(frame):
        dates, _, values = _matrix(rows, history=observed)
        name = dates.pop("model").iloc[0]
        if grid is None:
            grid = dates
            _grid(grid)
        elif not dates.equals(grid):
            raise ValueError(
                "Expected matching dates and metadata across models"
            )
        draws[name] = values
    return grid, draws


def sample_quantiles(
    frame: pd.DataFrame, levels: abc.Sequence[float]
) -> pd.DataFrame:
    """Converts each model's paths to linearly interpolated marginal quantiles.

    Args:
        frame: Sample rows from probabilistic or joint paths from paths.
        levels: Distinct probabilities strictly between zero and one.

    Returns:
        One prediction for each model, series, origin, horizon and quantile.
        Sample identities and dependence information are discarded.
    """
    probabilities = _validation.levels(levels)
    if probabilities is None:
        raise ValueError("Specify at least one quantile level")
    dates, draws = _draws(frame)
    grid = _distributions.expand(dates, "quantile", probabilities)
    result = []
    for name, values in draws.items():
        try:
            with np.errstate(over="raise", invalid="raise"):
                quantiles = np.quantile(values, probabilities, axis=1)
        except FloatingPointError as error:
            raise ValueError("Quantile interpolation overflow") from error
        result.append(grid.assign(model=name, prediction=quantiles.T.ravel()))
    return pd.concat(result, ignore_index=True)


def _probabilities(weights, names):
    """Normalizes nonnegative weights without overflowing their sum."""
    if (
        not isinstance(weights, abc.Mapping)
        or set(weights) != set(names)
        or any(
            not isinstance(w, numbers.Real)
            or isinstance(w, (bool, np.timedelta64))
            or not 0 <= w <= np.finfo(float).max
            for w in weights.values()
        )
        or not any(weights.values())
    ):
        raise ValueError("Provide nonnegative weights for every model")
    values = np.array([weights[key] for key in names], dtype=float)
    scaled = values / values.max()
    return scaled / scaled.sum()


def mix_samples(
    frame: pd.DataFrame,
    weights: abc.Mapping[str, float],
    *,
    num_samples: int = 1000,
    seed: int = 0,
    name: str = "mixture",
) -> pd.DataFrame:
    """Draws a mixture of whole paths, preserving each model's dependence.

    Args:
        frame: Aligned samples from one or more models. Counts may differ.
        weights: Fixed nonnegative weights keyed by model. The function
            normalizes these to sum to one.
        num_samples: Number of mixture paths at each origin.
        seed: Nonnegative integer for a local generator.
        name: Model label for the mixture.

    Returns:
        Sample rows with source_model and source_sample for each draw. Each
        origin gets independent draws, with replacement, from its own paths.
    """
    if (
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or not name.isprintable()
    ):
        raise ValueError("Expected a valid mixture model name")
    count = _validation.positive(num_samples, "num_samples")
    rng = kalman_system.generator(seed)
    dates, draws = _draws(frame)
    names = sorted(draws)
    chances = _probabilities(weights, names)
    chunks = []
    for _, group in dates.groupby("origin", sort=True):
        choice = rng.choice(len(names), size=count, p=chances)
        source = np.empty(count, dtype=int)
        values = np.empty((len(group), count))
        for index, model in enumerate(names):
            mask = choice == index
            source[mask] = rng.integers(draws[model].shape[1], size=mask.sum())
            values[:, mask] = draws[model][np.ix_(group.index, source[mask])]
        rows = _distributions.expand(group, "sample", np.arange(count))
        chunks.append(
            rows.assign(
                model=name,
                prediction=values.ravel(),
                source_model=np.tile(np.asarray(names)[choice], len(group)),
                source_sample=np.tile(source, len(group)),
            )
        )
    return pd.concat(chunks, ignore_index=True)


def _energy(actual, paths):
    """Evaluates the fair energy score, without self-pairs, in blocks."""
    count = len(paths)
    error = distance.cdist(paths, actual[None, :]).mean()
    separation = 0.0
    for start in range(0, count, 512):
        block = paths[start : start + 512]
        separation += distance.pdist(block).sum()
        for end in range(0, start, 512):
            separation += distance.cdist(block, paths[end : end + 512]).sum()
    return error - separation / (count * max(count - 1, 1))


def _variogram(actual, paths):
    """Computes order one-half variogram loss over unordered component pairs."""
    width = len(actual)
    if width == 1:
        return np.nan
    total = 0.0
    for index in range(1, width):
        observed = np.sqrt(np.abs(actual[:index] - actual[index]))
        estimates = np.sqrt(np.abs(paths[:, :index] - paths[:, [index]]))
        total += np.sum((observed - estimates.mean(axis=0)) ** 2)
    return total / (width * (width - 1) // 2)


def _losses(actual, values):
    """Scales before subtraction to handle large but finite forecasts."""
    unit = max(np.max(np.abs(actual)), np.max(np.abs(values)), 1.0e-300)
    truth, paths = actual / unit, values.T / unit
    try:
        with np.errstate(over="raise", invalid="raise"):
            return (
                _energy(truth, paths) * unit,
                _variogram(truth, paths) * unit,
            )
    except FloatingPointError as error:
        raise ValueError("Joint score exceeds float64 range") from error


def _mean(scores):
    """Averages scores without overflowing the intermediate sum."""
    maximum = scores.abs().max()
    if maximum == 0 or np.isnan(maximum):
        return maximum
    return (scores.to_numpy() / maximum).mean() * maximum


def joint_scores(
    frame: pd.DataFrame,
    *,
    by: tuple[str, ...] = (),
    as_of: str | datetime.date | np.datetime64 | None = None,
) -> pd.DataFrame:
    """Scores full sample paths using energy and order one-half variograms.

    The energy score is the fair one: its expected value is the same for any
    number of samples. It can fall below zero for a single origin.

    Args:
        frame: Aligned historical sample rows with actuals and release times.
        by: Additional groups from origin, horizon and unique_id. The default
            scores one joint vector per origin across all series and leads.
        as_of: Only score vectors whose last outcome arrived before this time.

    Returns:
        Means over n complete origins for each model and requested group.
        n_components counts the coordinates per path, n_samples the draws.
        Lower is better for each score. A single component yields fair CRPS
        and an undefined variogram.
    """
    if (
        not isinstance(by, tuple)
        or any(key not in ("origin", "horizon", "unique_id") for key in by)
        or len(by) != len(set(by))
    ):
        raise ValueError("Expected distinct joint score grouping columns")
    dates, draws = _draws(frame, history=True)
    cutoff = None if as_of is None else _cutoff(as_of)
    coordinates = tuple(key for key in by if key != "origin")
    key_names = ("origin", *coordinates)
    actual = _values(dates, "actual")
    rows = []
    for loc in scoring.positions(dates, key_names).values():
        released = dates["available_at"].iloc[loc]
        if cutoff is not None and released.max() >= cutoff:
            continue
        group = {key: dates[key].iloc[loc[0]] for key in by}
        for name, values in draws.items():
            energy, variogram = _losses(actual[loc], values[loc])
            rows.append(
                {
                    "model": name,
                    **group,
                    "n_samples": values.shape[1],
                    "n_components": len(loc),
                    "energy": energy,
                    "variogram": variogram,
                }
            )
    if not rows:
        raise ValueError("No complete joint observations released before as_of")
    keys = ["model", *by, "n_samples", "n_components"]
    results = pd.DataFrame(rows).groupby(keys, as_index=False, sort=False)
    return results.agg(
        n=("energy", "size"),
        energy=("energy", _mean),
        variogram=("variogram", _mean),
    )
