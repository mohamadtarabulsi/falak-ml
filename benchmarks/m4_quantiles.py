# SPDX-License-Identifier: SUL-1.0
"""Compare two tree stacks on identical probabilistic forecasts from M4."""

import argparse
import pathlib

import numpy as np
import pandas as pd

from benchmarks import m4_ensemble
from benchmarks import m4_global
from falak_ml.forecast import _pooled_quantiles
from falak_ml.forecast import _quantile_trees
from falak_ml.forecast import cqr

_LEVELS = (0.1, 0.5, 0.9)


def candidates(
    train: np.ndarray, horizon: int, periods: tuple[int, ...]
) -> np.ndarray:
    """Adds empirical errors to each repeated cycle at a single origin."""
    if len(train) <= max(periods) or not np.isfinite(train).all():
        raise ValueError("Each candidate needs a complete finite cycle")
    forecasts = []
    for lag in periods:
        changes = train[lag:] - train[:-lag]
        # Scale one-cycle errors by the square root of cycles ahead.
        spread = np.quantile(changes, _LEVELS)
        cycles = np.arange(horizon) // lag + 1
        level = np.resize(train[-lag:], horizon)
        forecasts.append(level[:, None] + np.sqrt(cycles[:, None]) * spread)
    return np.stack(forecasts, axis=-1)


def designs(
    history: dict[str, np.ndarray], horizon: int, periods: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns two complete validation windows and one unlabeled forecast."""
    blocks = []
    references = []
    labels = []
    for offset in (2 * horizon, horizon, 0):
        features = []
        reference = []
        targets = []
        for key in sorted(history):
            values = history[key]
            stop = len(values) - offset
            if stop <= 0:
                raise ValueError("Need two validation windows plus history")
            train = values[:stop]
            features.append(candidates(train, horizon, periods))
            reference.append(np.full(horizon, train[-1]))
            if offset:
                targets.append(values[stop : stop + horizon])
        blocks.append(features)
        references.append(reference)
        if offset:
            labels.append(targets)
    return np.asarray(blocks), np.asarray(references), np.asarray(labels)


def predictions(
    points: np.ndarray, reference: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    """Uses one grid for both learners and verifies each feature matrix."""
    # pylint: disable=import-outside-toplevel,protected-access
    from autogluon.timeseries.models.ensemble.array_based.regressor import (
        per_quantile_tabular,
    )

    def model(rounds):
        return per_quantile_tabular.PerQuantileTabularEnsembleRegressor(
            quantile_levels=list(_LEVELS),
            model_name="GBM",
            model_hyperparameters={"num_boost_round": rounds, "num_threads": 1},
        )

    ag = model(32)
    falak = _quantile_trees.QuantileTrees(_LEVELS)
    flat = points.reshape(-1, *points.shape[-2:])
    for i in range(len(_LEVELS)):
        pd.testing.assert_frame_equal(
            _quantile_trees._get_feature_df(flat, i),
            ag._get_feature_df(points, i),
            check_exact=True,
        )
    train = points[:-1]
    future = points[-1:]
    falak.fit(
        flat[: y.size], reference[:-1].ravel(), y.ravel(), sample_weight=None
    )
    result = falak.predict(flat[y.size :], reference[-1].ravel())
    mean = points[..., 1:2, :]
    results = {
        "equal": future[0].mean(axis=-1),
        "falak": result.reshape(future.shape[1:-1]),
    }
    for name, learner in [("autogluon_32", ag), ("autogluon_256", model(256))]:
        learner.fit(mean[:-1], train, y)
        _, external = learner.predict(mean[-1:], future)
        results[name] = external[0]
        results[f"{name}_sorted"] = np.sort(external[0], axis=-1)
    return results


def pooled_predictions(
    points: np.ndarray, reference: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    """Compares stacks with access to every candidate at every level."""
    # pylint: disable=import-outside-toplevel,protected-access
    from autogluon.timeseries.models.ensemble.array_based.regressor import (
        tabular,
    )

    flat = points.reshape(-1, *points.shape[-2:])
    mean = points[..., 1:2, :]
    future = points[-1:]
    results = {"equal": future[0].mean(axis=-1)}
    for name, model in [
        ("falak_boosted", _quantile_trees.QuantileTrees(_LEVELS)),
        ("falak_pooled", _pooled_quantiles.PooledQuantiles(_LEVELS)),
    ]:
        model.fit(
            flat[: y.size],
            reference[:-1].ravel(),
            y.ravel(),
            sample_weight=None,
        )
        result = model.predict(flat[y.size :], reference[-1].ravel())
        results[name] = result.reshape(future.shape[1:-1])

    for rounds in (64, 256):
        ag = tabular.TabularEnsembleRegressor(
            quantile_levels=list(_LEVELS),
            model_name="GBM",
            model_hyperparameters={"num_boost_round": rounds, "num_threads": 1},
        )
        # Falak omits the four duplicate medians at the start of each row.
        raw = ag._get_feature_df(mean, points)
        pd.testing.assert_frame_equal(
            _pooled_quantiles._get_feature_df(flat, _LEVELS),
            raw.iloc[:, points.shape[-1] :],
            check_exact=True,
        )
        ag.fit(mean[:-1], points[:-1], y)
        _, external = ag.predict(mean[-1:], future)
        name = f"autogluon_{rounds}"
        results[name] = external[0]
        results[f"{name}_sorted"] = np.sort(external[0], axis=-1)
    return results


def _rows(history, forecast, offset):
    """Indexes M4 steps by relative time because calendar dates are absent."""
    n_series, horizon, levels = forecast.shape
    origin = pd.Timestamp("2000-01-01") + pd.Timedelta(offset, "D")
    steps = np.tile(np.repeat(np.arange(1, horizon + 1), levels), n_series)
    return pd.DataFrame(
        {
            "model": "falak_pooled",
            "unique_id": np.repeat(sorted(history), horizon * levels),
            "ds": origin + pd.to_timedelta(steps - 1, unit="D"),
            "origin": origin,
            "horizon": steps,
            "quantile": np.tile(_LEVELS, n_series * horizon),
            "prediction": forecast.ravel(),
        }
    )


def calibrations(history, forecasts, horizon, periods):
    """Calibrates the refit using predictions made one block earlier."""
    previous = {
        key: series[:-horizon]
        for key, series in history.items()
        if len(series) - 3 * horizon > max(periods)
    }
    points, reference, y = designs(previous, horizon, periods)
    flat = points.reshape(-1, *points.shape[-2:])
    model = _pooled_quantiles.PooledQuantiles(_LEVELS)
    model.fit(
        flat[: y.size], reference[:-1].ravel(), y.ravel(), sample_weight=None
    )
    expected = model.predict(flat[y.size :], reference[-1].ravel())
    calibration = _rows(
        previous, expected.reshape(len(previous), horizon, len(_LEVELS)), 0
    )
    observed = np.concatenate([history[k][-horizon:] for k in sorted(previous)])
    calibration["actual"] = np.repeat(observed, len(_LEVELS))
    calibration["available_at"] = calibration["ds"]
    targets = _rows(history, forecasts, horizon)
    results = {}
    for name, floor in (("cqr", None), ("cqr_scaled", 1e-6)):
        adjusted = cqr.conformalized_quantiles(
            calibration, targets, by=(), symmetric=False, width_floor=floor
        ).sort_values(["unique_id", "horizon"])
        values = adjusted[["lower", "prediction", "upper"]].to_numpy()
        results[name] = values.reshape(forecasts.shape)
        np.testing.assert_array_equal(results[name][..., 1], forecasts[..., 1])
        np.testing.assert_equal(
            adjusted["n_calibration"].to_numpy(),
            np.full(len(targets) // 3, observed.size),
        )
    return results


def scores(
    split: str,
    forecasts: dict[str, np.ndarray],
    history: dict[str, np.ndarray],
    test: pd.DataFrame,
) -> pd.DataFrame:
    """Scores medians, three quantiles and raw interval reliability by item."""
    ids = sorted(history)
    actual = test.to_numpy()
    if list(test.index) != ids or not np.isfinite(actual).all():
        raise ValueError("Unexpected holdout rows")
    last = np.array([history[key][-1] for key in ids])[:, None]
    truth = m4_ensemble.direction(actual, last)
    results = []
    for model, pred in forecasts.items():
        if pred.shape != (*actual.shape, 3) or not np.isfinite(pred).all():
            raise ValueError("Invalid forecast grid")
        lower, median, upper = np.moveaxis(pred, -1, 0)
        delta = actual[..., None] - pred
        loss = delta * (_LEVELS - (delta < 0))
        missed = m4_ensemble.direction(median, last) != truth
        results.append(
            pd.DataFrame(
                {
                    "split": split,
                    "model": model,
                    "unique_id": ids,
                    "mae": np.abs(actual - median).mean(axis=1),
                    "misses": missed.sum(axis=1),
                    "covered": ((lower <= actual) & (actual <= upper)).mean(
                        axis=1
                    ),
                    "width": (upper - lower).mean(axis=1),
                    "crossed": ((lower > median) | (median > upper)).sum(
                        axis=1
                    ),
                    "loss": 2 * loss.mean(axis=2).sum(axis=1),
                    "volume": np.abs(actual).sum(axis=1),
                }
            )
        )
    return pd.concat(results, ignore_index=True)


def main() -> None:
    """Freezes both splits before reading either published holdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Compare stacks that use all levels as features",
    )
    args = parser.parse_args()
    compare = pooled_predictions if args.pooled else predictions
    frozen = []
    for split, periods in m4_ensemble.TASKS:
        history = split.history(args.folder)
        inputs = designs(history, split.horizon, periods)
        forecasts = compare(*inputs)
        if args.pooled:
            forecasts.update(
                calibrations(
                    history, forecasts["falak_pooled"], split.horizon, periods
                )
            )
        frozen.append((split.name, history, forecasts))
        print(split.name, "forecasts frozen", flush=True)

    results = []
    for name, history, forecasts in frozen:
        test = m4_global.read(args.folder, f"{name}-test")
        rows = scores(name, forecasts, history, test)
        results.append(rows)
        summary = rows.groupby("model").agg(
            {
                "mae": "mean",
                "misses": "sum",
                "covered": "mean",
                "width": "mean",
                "crossed": "sum",
                "loss": "sum",
                "volume": "sum",
            }
        )
        summary["wql"] = summary.pop("loss") / summary.pop("volume")
        print(name, summary.to_string(), sep="\n")
    pd.concat(results, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
