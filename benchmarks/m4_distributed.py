# SPDX-License-Identifier: SUL-1.0
"""Compares distributed lag regressions with different row placements on M4."""

import argparse
import pathlib
import time

import numpy as np
import pandas as pd

from benchmarks import m4_global
from falak_ml import forecast

_SPLITS = (
    m4_global.Split("Weekly", 13, 52, "W-SUN"),
    m4_global.Split("Hourly", 48, 24, "h"),
)


def panel(history, freq):
    """Aligns time indices without rescaling series or filling missing rows."""
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range(
                        end="2020-12-27", periods=len(values), freq=freq
                    ),
                    "y": values,
                }
            )
            for key, values in history.items()
        ],
        ignore_index=True,
    )


def predict(client, split, train, mix, scale):
    """Fits two partitions and returns ordered local predictions."""
    from lightgbm import dask  # pylint: disable=import-outside-toplevel

    config = forecast.distributed_model(
        client,
        estimator=dask.DaskLGBMRegressor(
            n_estimators=100,
            random_state=0,
            verbosity=-1,
        ),
        partitions=2,
        lags=split.lags,
        windows=(),
        ewm=(),
        calendar=False,
        mix_rows=mix,
        scale=scale,
    )
    start = time.perf_counter()
    fitted = forecast.fit_distributed(
        train, config, freq=split.freq, horizon=split.horizon
    )
    elapsed = time.perf_counter() - start
    result = fitted.to_local().predict()
    table = result.pivot(index="unique_id", columns="ds", values="prediction")
    if (
        table.shape[1] != split.horizon
        or not table.index.equals(pd.Index(sorted(train.unique_id.unique())))
        or not np.isfinite(table.to_numpy()).all()
    ):
        raise ValueError("Invalid distributed forecast keys or values")
    return table.to_numpy(), elapsed


def evaluate(client, folder, split, repeats):
    """Alternates fit order and opens test labels only after forecasting."""
    history = split.history(folder)
    train = panel(history, split.freq)
    predictions = {}
    for trial in range(repeats):
        variants = [(False, False), (True, False), (False, True), (True, True)]
        for mix, scale in variants if trial % 2 == 0 else reversed(variants):
            predictions[trial, mix, scale] = predict(
                client, split, train, mix, scale
            )
    test = m4_global.read(folder, f"{split.name}-test")
    if list(test.index) != sorted(history) or test.shape[1] != split.horizon:
        raise ValueError("M4 test labels do not match training keys")
    actual = test.to_numpy()
    series = [history[key] for key in test.index]
    reference = np.array([v[-1] for v in series])[:, None]
    scales = np.array(
        [np.abs(v[split.period :] - v[: -split.period]).mean() for v in series]
    )[:, None]
    if not (scales > 0).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid test labels or seasonal scales")
    rows = []
    for (trial, mix, scale), (values, elapsed) in predictions.items():
        errors = np.abs(values - actual)
        misses = np.sign(values - reference) != np.sign(actual - reference)
        rows.append(
            {
                "split": split.name,
                "trial": trial,
                "mix": mix,
                "scale": scale,
                "mae": errors.mean(),
                "mase": (errors / scales).mean(),
                "misses": misses.sum(),
                "predictions": errors.size,
                "fit_seconds": elapsed,
            }
        )
    return pd.DataFrame(rows)


def main():
    """Writes one row per model, trial and M4 task."""
    from distributed import Client  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with Client(
        n_workers=2, threads_per_worker=1, dashboard_address=None
    ) as client:
        rows = [
            evaluate(client, args.folder, split, args.repeats)
            for split in _SPLITS
        ]
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
