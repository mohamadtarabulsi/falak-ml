# SPDX-License-Identifier: SUL-1.0
"""Reconstructs coherent empirical paths from historical forecast intervals."""

import dataclasses
import datetime
import fractions
import math
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import joint
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.joint import _grid
from falak_ml.forecast.recalibration import _panels
from falak_ml.forecast.wis import _probabilities
from falak_ml.forecast.wis import _select


@dataclasses.dataclass(frozen=True)
class JointIntervals:
    """Simultaneous bands and complete empirical draws, indexed by origin."""

    bands: pd.DataFrame
    paths: pd.DataFrame

    def scores(
        self, *, as_of: str | datetime.date | np.datetime64 | None = None
    ) -> pd.DataFrame:
        """Compares raw and adjusted bands on identical, fully observed issues.

        Args:
            as_of: Include only origins whose last target was released strictly
                before this time. The default evaluates every observed issue.

        Returns:
            One row per model. n counts scored origins, n_pending counts issues
            awaiting releases and n_cold counts released issues lacking enough
            calibration history. Width and marginal coverage average over all
            coordinates. Joint coverage requires all coordinates inside at once.
            Energy and variogram assess the empirical sample paths.
        """
        if "actual" not in self.bands:
            raise ValueError("Scoring requires observed targets")
        keys = ["model", "origin"]
        ready = self.bands.groupby(keys, sort=False).available_at.transform(
            "max"
        )
        released = ready.notna() if as_of is None else ready < _cutoff(as_of)
        warm = self.bands["calibrated"]
        valid = self.bands[released & warm]
        if valid.empty:
            raise ValueError("No released and calibrated origins")
        losses = joint.joint_scores(self.paths, as_of=as_of).set_index("model")
        for label, mask in (("pending", ~released), ("cold", released & ~warm)):
            counts = self.bands[mask].groupby("model").origin.nunique()
            losses[f"n_{label}"] = counts.reindex(losses.index, fill_value=0)
        losses["level"] = valid["level"].iat[0]
        for prefix in ("raw_", ""):
            lower = valid[f"{prefix}lower"]
            upper = valid[f"{prefix}upper"]
            hit = valid["actual"].between(lower, upper)
            groups = [valid["model"], valid["origin"]]
            complete = hit.groupby(groups).all()
            losses[f"{prefix}joint_coverage"] = complete.groupby(level=0).mean()
            losses[f"{prefix}marginal_coverage"] = hit.groupby(groups[0]).mean()
            losses[f"{prefix}mean_width"] = (
                (upper - lower).groupby(groups[0]).mean()
            )
        return losses.reset_index()


@dataclasses.dataclass(frozen=True)
class _Grid:
    """Rows in issue, series, lead order and endpoints on the same grid."""

    dates: pd.DataFrame
    lower: np.ndarray
    upper: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    def values(self, name):
        """Indexes one vector per origin."""
        return self.dates[name].to_numpy().reshape(self.lower.shape)

    def keys(self):
        """Returns the coordinates shared by every issue."""
        return self.dates.iloc[: self.lower.shape[1]][["unique_id", "horizon"]]


def _read(frame, *, history, endpoints, min_scale):
    """Selects central intervals and checks cross-model alignment."""
    grids = {}
    index = None
    for name, (dates, levels, values) in _panels(
        frame, history=history
    ).items():
        _grid(dates)
        if isinstance(dates["unique_id"].dtype, pd.CategoricalDtype):
            dates["unique_id"] = dates["unique_id"].astype(object)
        dates = dates.sort_values(["origin", "unique_id", "horizon"])
        ordered = values[dates.index]
        dates = dates.reset_index(drop=True)
        metadata = dates.drop(columns="model")
        if index is not None and not index.equals(metadata):
            raise ValueError("Expected aligned models with identical metadata")
        index = metadata
        if "bridge" in dates:
            bridge = dates["bridge"]
            if (
                bridge.dtype.kind not in "iu"
                or bridge.isna().any()
                or (bridge < 0).any()
                or dates.groupby(["origin", "unique_id"]).bridge.nunique().max()
                > 1
            ):
                raise ValueError(
                    "Expected one nonnegative bridge per series and origin"
                )
        count = dates["origin"].nunique()
        try:
            intervals = _select("quantile", levels, ordered, endpoints)
        except ValueError as exc:
            raise ValueError(
                "Expected both central interval endpoints"
            ) from exc
        lower, upper = (endpoint.reshape(count, -1) for endpoint in intervals.T)
        center = lower / 2 + upper / 2
        scale = np.maximum(upper / 2 - lower / 2, min_scale)
        if np.any(scale == 0):
            raise ValueError(
                "Specify a positive min_scale for zero-width intervals"
            )
        grids[name] = _Grid(dates, lower, upper, center, scale)
    return grids


def _schedule(source, target, stride, window):
    """Selects whole residual vectors for the same reporting delays."""
    if not source.keys().equals(target.keys()) or (
        ("bridge" in source.dates) != ("bridge" in target.dates)
    ):
        raise ValueError(
            "Expected matching series, horizons and bridge metadata"
        )
    releases = source.values("available_at").max(axis=1)
    order = np.argsort(releases, kind="stable")
    arrivals = releases[order]
    queries = target.values("origin")[:, 0]
    if "bridge" in source.dates:
        delays = source.values("bridge")
        requested = target.values("bridge")
    for row, stop in enumerate(np.searchsorted(arrivals, queries, side="left")):
        candidates = order[:stop]
        if "bridge" in source.dates:
            candidates = candidates[
                np.all(delays[candidates] == requested[row], axis=1)
            ]
        chosen = candidates[::-stride][:window]
        end = releases[chosen[0]] if chosen.size else pd.NaT
        yield row, chosen, end


def _draws(size, samples, seed, origin):
    """Draws full cycles plus a random subset of remaining trajectories."""
    # A given origin is reproducible in isolation or as part of a longer run.
    stamp = pd.Timestamp(origin)
    generator = np.random.default_rng(
        [
            seed,
            stamp.toordinal(),
            stamp.hour,
            stamp.minute,
            stamp.second,
            stamp.microsecond,
            stamp.nanosecond,
        ]
    )
    cycles, remainder = divmod(samples, size)
    full = np.tile(np.arange(size), cycles)
    subset = generator.choice(size, remainder, replace=False)
    return generator.permutation(np.concatenate([full, subset]))


def _calibrate(
    source, target, *, level, min_count, window, stride, samples, seed
):
    """Ranks maxima across all coordinates and resamples signed errors."""
    residuals = (
        source.values("actual").astype(float) - source.center
    ) / source.scale
    scores = np.abs(residuals).max(axis=1)
    coverage = fractions.Fraction(str(level))
    count, dimension = target.lower.shape
    sizes = np.zeros(count, dtype=int)
    ends = [pd.NaT] * count
    factors = np.full((count, 1), np.nan)
    path_values = []
    origins = []
    issued = source.values("origin")[:, 0]
    queries = target.values("origin")[:, 0]
    for row, selected, end in _schedule(source, target, stride, window):
        size = len(selected)
        sizes[row] = size
        ends[row] = end
        rank = math.ceil((size + 1) * coverage)
        if size < max(min_count, rank):
            continue
        factors[row] = np.partition(scores[selected], rank - 1)[rank - 1]
        positions = selected[_draws(size, samples, seed, queries[row])]
        draws = target.center[row] + target.scale[row] * residuals[positions]
        path_values.append(draws.T.ravel())
        origins.append(np.tile(issued[positions], dimension))
    ready = ~np.isnan(factors)
    radii = target.scale * factors
    bands = target.dates.assign(
        level=level,
        raw_lower=target.lower.ravel(),
        raw_upper=target.upper.ravel(),
        lower=np.where(ready, target.center - radii, target.lower).ravel(),
        upper=np.where(ready, target.center + radii, target.upper).ravel(),
        calibrated=ready.repeat(dimension),
        factor=factors.repeat(dimension),
        n_calibration=sizes.repeat(dimension),
        calibration_end=np.repeat(
            pd.to_datetime(ends).as_unit("ns"), dimension
        ),
    )
    locations = target.dates[bands["calibrated"]]
    paths = _distributions.expand(locations, "sample", np.arange(samples))
    paths["prediction"] = np.concatenate(path_values) if origins else []
    paths["source_origin"] = np.concatenate(origins) if origins else pd.NaT
    return bands, paths


def calibrate_joint_intervals(
    history: pd.DataFrame,
    targets: pd.DataFrame | None = None,
    *,
    level: float = 0.8,
    window: int | None = None,
    stride: int = 1,
    min_count: int = 1,
    min_scale: float = 0.0,
    num_samples: int = 100,
    seed: int = 0,
) -> JointIntervals:
    """Calibrates a simultaneous forecast region and draws empirical paths.

    Args:
        history: Aligned historical quantile forecasts with actuals and
            releases. A complete panel supplies one residual vector per origin.
        targets: Optional later holdout or live forecasts. Only history supplies
            residuals. Omit to replay history using strictly earlier releases.
        level: Requested simultaneous coverage and central input interval level.
        window: Maximum number of calibration vectors after striding.
        stride: Spacing between vectors counting back from the latest release
            with the same reporting delays.
        min_count: Minimum complete vectors in addition to the rank requirement.
        min_scale: Floor on each half-width in target units. Zero rejects
            degenerate intervals.
        num_samples: Number of balanced empirical draws per calibrated issue.
        seed: Nonnegative integer controlling random subsets and draw order.

    Returns:
        Simultaneous bands for each model and full paths for calibrated issues.
        When the requested rank is unavailable, bands retain the raw endpoints,
        calibrated is false and no paths are drawn for that issue.
    """
    endpoints = _probabilities((level,))[1:]
    stride = _validation.positive(stride, "stride")
    min_count = _validation.positive(min_count, "min_count")
    samples = _validation.positive(num_samples, "num_samples")
    if (
        not isinstance(seed, numbers.Integral)
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("Expected a nonnegative integer seed")
    if (
        not isinstance(min_scale, numbers.Real)
        or isinstance(min_scale, (bool, np.timedelta64))
        or not math.isfinite(min_scale)
        or min_scale < 0
    ):
        raise ValueError("Expected a nonnegative finite min_scale")
    if window is not None:
        window = _validation.positive(window, "window")
        if (
            min_count > window
            or (window + 1) * fractions.Fraction(str(level)) > window
        ):
            raise ValueError(
                "Window too small for min_count and requested rank"
            )
    settings = dict(endpoints=endpoints, min_scale=float(min_scale))
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            source = _read(history, history=True, **settings)
            destination = source
            if targets is not None:
                destination = _read(targets, history=False, **settings)
                if history["ds"].max() >= targets["origin"].min():
                    raise ValueError(
                        "History dates must precede all target origins"
                    )
                if not destination.keys() <= source.keys():
                    raise ValueError("Expected a matching historical model")
            results = [
                _calibrate(
                    source[name],
                    grid,
                    level=float(level),
                    min_count=min_count,
                    window=window,
                    stride=stride,
                    samples=samples,
                    seed=int(seed),
                )
                for name, grid in destination.items()
            ]
        except FloatingPointError as exc:
            raise ValueError(
                "Interval calibration exceeded numeric range"
            ) from exc
    bands, paths = zip(*results)
    return JointIntervals(
        pd.concat(bands, ignore_index=True), pd.concat(paths, ignore_index=True)
    )
