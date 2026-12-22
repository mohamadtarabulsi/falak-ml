# SPDX-License-Identifier: SUL-1.0
"""Samples neural forecasts and optionally recalibrates their marginal ranks."""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _joint_neural_data as datasets
from falak_ml.forecast import _shared
from falak_ml.forecast import _validation


def _prefix(history: pd.DataFrame, first: pd.Timestamp) -> pd.DataFrame:
    """Keeps release metadata aligned when reserving calibration blocks."""
    mask = history["ds"] < first
    prefix = history.loc[mask].copy()
    prefix.attrs.pop("forecast_inputs", None)
    for attr in ("forecast_releases", "forecast_known_at"):
        if attr in history.attrs:
            prefix.attrs[attr] = _shared.Shared(
                np.asarray(history.attrs[attr])[mask]
            )
    return prefix


def _slice(grid, stop, end, ahead=0):
    """Keeps only released targets and corrects each series' context length."""
    clipped = dataclasses.replace(
        grid,
        targets=grid.targets[:, :stop],
        known=grid.known[:, : end + ahead],
        horizon=end - stop,
    )
    if hasattr(grid, "lengths"):
        return dataclasses.replace(
            clipped, lengths=np.full(len(grid.targets), stop)
        )
    return clipped


def randomized_ranks(
    actual: np.ndarray, draws: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Randomizes the observation's rank among ties, including itself."""
    observed = actual[..., None]
    below = (draws < observed).sum(axis=-1)
    equal = (draws == observed).sum(axis=-1)
    return (below + rng.random(actual.shape) * (equal + 1)) / (
        draws.shape[-1] + 1
    )


def adjust_ranks(
    paths: np.ndarray, ranks: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Maps each path's marginal ranks through held-out empirical quantiles."""
    count = paths.shape[-1]
    # Random tie-breaking avoids favoring small sample IDs on sparse counts.
    order = np.lexsort((rng.random(paths.shape), paths), axis=-1)
    sorted_draws = np.take_along_axis(paths, order, axis=-1)
    # Anchor both endpoints to preserve the full range with few observations.
    endpoints = np.zeros_like(ranks[:1])
    levels = np.concatenate((endpoints, np.sort(ranks, axis=0), endpoints + 1))
    positions = (np.arange(count) + 0.5) * (len(levels) - 1) / count
    lower = positions.astype(int)
    weight = (positions - lower)[:, None, None]
    adjusted = levels[lower] * (1 - weight) + levels[lower + 1] * weight
    indices = np.minimum((adjusted * count).astype(int), count - 1)
    values = np.take_along_axis(sorted_draws, indices.transpose(1, 2, 0), -1)
    result = np.empty_like(paths)
    np.put_along_axis(result, order, values, axis=-1)
    return result


@dataclasses.dataclass(frozen=True)
class Sampler:
    """Local random streams and output settings shared across origins."""

    count: int
    levels: np.ndarray | None
    seed: int
    calibration_windows: int
    calibration_stride: int | None = None

    @classmethod
    def create(
        cls, count, levels, seed, calibration_windows, calibration_stride=None
    ) -> Sampler:
        """Validates sampling settings before importing PyTorch."""
        windows.check_seed(seed)
        count = _validation.positive(count, "num_samples")
        if (
            not isinstance(calibration_windows, (int, np.integer))
            or isinstance(calibration_windows, (bool, np.timedelta64))
            or calibration_windows < 0
        ):
            raise ValueError(
                "calibration_windows must be a nonnegative integer"
            )
        if calibration_windows and count < 2:
            raise ValueError("Calibration requires at least two samples")
        if calibration_stride is not None:
            calibration_stride = _validation.positive(
                calibration_stride, "calibration_stride"
            )
            if not calibration_windows:
                raise ValueError(
                    "calibration_stride requires calibration_windows"
                )
        return cls(
            count,
            _validation.levels(levels),
            int(seed),
            int(calibration_windows),
            calibration_stride,
        )

    def run(
        self, backend, model, recipe, history, future, freq, *, evidence=None
    ) -> pd.DataFrame:
        """Returns one row per path or quantile, keyed like the request."""
        if self.calibration_windows:
            grid, raw, draws = self._calibrated(
                backend, model, recipe, history, future, freq, evidence
            )
            if evidence is not None:
                # Keep paths paired through alignment and publication gaps.
                draws = np.concatenate([raw, draws], axis=-1)
        else:
            grid, network = model.prepare_network(history, future, freq=freq)
            draws = backend.simulate(
                recipe, network, grid, self.count, self.seed
            )
        return self._format(grid, recipe, draws)

    def batches(self, backend, recipe, network):
        """Creates a separate random stream for each distinct bridge length."""
        seeds = itertools.count(self.seed)

        def simulate(grid):
            draws = backend.simulate(
                recipe, network, grid, self.count, next(seeds) % (2**32)
            )
            return self._format(grid, recipe, draws)

        return simulate

    def _format(self, grid, recipe, draws):
        """Labels the trajectories or aggregates them at the given levels."""
        labels = np.arange(draws.shape[-1])
        if self.levels is not None:
            labels = self.levels
            discrete = recipe.likelihood in windows.COUNT_MODELS
            method = "inverted_cdf" if discrete else "linear"
            draws = np.quantile(draws, labels, axis=1, method=method).T
        frame = grid.keys.iloc[
            np.repeat(np.arange(len(draws)), len(labels))
        ].copy()
        frame["sample" if self.levels is None else "quantile"] = np.tile(
            labels, len(draws)
        )
        frame["prediction"] = draws.ravel()
        return frame.sort_index(kind="stable").reset_index(drop=True)

    def _calibrated(
        self, backend, model, recipe, history, future, freq, evidence
    ):
        """Freezes the network before the first retrospective issuance."""
        dates = pd.DatetimeIndex(future["ds"].unique()).sort_values()
        origin = future.attrs.get("forecast_origin", dates[0])
        if origin not in dates:
            raise ValueError("forecast_origin must occur in the forecast grid")
        horizon = len(dates) - dates.get_loc(origin)
        splits = windows.splits(
            history,
            self.calibration_windows,
            horizon,
            len(future.columns) > 2,
            stride=self.calibration_stride,
        )
        stop, first = splits[0]
        periods = pd.DatetimeIndex(history["ds"].unique()).sort_values()
        if model is recipe:
            grid = datasets.block_grid(recipe, history, future, freq)
            prefix = _prefix(history, periods[stop])
            if prefix.empty:
                raise ValueError("Calibration needs released training history")
            training = _slice(grid, stop, stop)
            network = backend.train(recipe, training, prefix, freq)[0]
        else:
            grid, network = model.prepare_network(history, future, freq=freq)
            if model.cutoff >= periods[first]:
                raise ValueError("Calibration must follow the training cutoff")
        draws = backend.simulate(recipe, network, grid, self.count, self.seed)
        rng = np.random.default_rng(self.seed)
        ranks = []
        size = len(grid.targets)
        if evidence is not None:
            releases = history.attrs.get("forecast_releases", history["ds"])
            labels = history.assign(available_at=releases).sort_values(
                ["unique_id", "ds"]
            )
        # Only dates are known beyond the horizon of an earlier forecast.
        ahead = 0 if len(future.columns) > 2 else recipe.block_size
        for stop, start in splits:
            end = start + horizon
            retrospective = _slice(grid, stop, end, ahead)
            seed = int(rng.integers(0, 2**32))
            paths = backend.simulate(
                recipe, network, retrospective, self.count, seed
            ).reshape(size, -1, self.count)
            actual = grid.targets[:, start:end]
            ranks.append(randomized_ranks(actual, paths[:, -horizon:], rng))
            if evidence is not None:
                selected = labels.loc[
                    labels["ds"].isin(periods[start:end]),
                    ["unique_id", "ds", "available_at"],
                ]
                evidence.append(
                    selected.assign(
                        origin=origin,
                        calibration_origin=periods[start],
                        context_end=periods[stop - 1],
                        horizon=np.tile(
                            np.arange(1, horizon + 1, dtype=np.int64), size
                        ),
                        actual=actual.ravel(),
                        raw_median=np.median(
                            paths[:, -horizon:], axis=-1
                        ).ravel(),
                        rank=ranks[-1].ravel(),
                    )
                )
        adjusted = draws.copy()
        scored = adjusted.reshape(size, -1, self.count)[:, -horizon:]
        scored[:] = adjust_ranks(scored, np.stack(ranks), rng)
        return grid, draws, adjusted
