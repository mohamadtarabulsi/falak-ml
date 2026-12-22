# SPDX-License-Identifier: SUL-1.0
"""Compares greedy ensembles on the published M4 weekly and hourly splits."""

import argparse
import pathlib
import tempfile

import numpy as np
import pandas as pd

from benchmarks import m4_global
from falak_ml import forecast

_WINDOWS = 2
_SIZE = 100
TASKS = (
    (m4_global.Split("Weekly", 13, 52, "W-SUN"), (1, 4, 13, 52)),
    (m4_global.Split("Hourly", 48, 24, "h"), (1, 24, 48, 168)),
)
_KEYS = ["unique_id", "ds"]


def panel(
    history: dict[str, np.ndarray],
    split: m4_global.Split,
    periods: tuple[int, ...],
) -> pd.DataFrame:
    """Keeps enough history for all candidates at both validation origins."""
    # AutoGluon 1.6.1 requires two extra rows to retain seasonality.
    length = max(periods) + 2 + _WINDOWS * split.horizon
    if min(map(len, history.values())) < length:
        raise ValueError("Incomplete cycles before validation")
    dates = pd.date_range(end="2020-12-27", periods=length, freq=split.freq)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(list(history), length),
            "ds": np.tile(dates, len(history)),
            "y": np.concatenate([row[-length:] for row in history.values()]),
        }
    )


def native(
    train: pd.DataFrame, split: m4_global.Split, periods: tuple[int, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the validation grid and forecasts with both weight policies."""
    models = {f"lag{lag}": forecast.seasonal(lag) for lag in periods}
    run = forecast.run(
        train,
        models,
        horizon=split.horizon,
        windows=_WINDOWS,
        step=split.horizon,
        freq=split.freq,
        level=None,
        select=False,
        ensemble=False,
    )
    validation = run.backtest.pivot(
        index=_KEYS, columns="model", values="prediction"
    )
    future = run.future.pivot(index=_KEYS, columns="model", values="prediction")
    future["equal"] = future.mean(axis=1)
    for name, by in (("global", ()), ("per_lead", ("horizon",))):
        fit = forecast.blend(
            run,
            by=by,
            metric="mae",
            ensemble_size=_SIZE,
            candidates=list(models),
        )
        future[name] = fit.future.set_index(_KEYS)["prediction"]
    return validation, future


def external(
    train: pd.DataFrame, split: m4_global.Split, periods: tuple[int, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fits the official AutoGluon predictor, retaining all validation rows."""
    import autogluon.timeseries as ag  # pylint: disable=import-outside-toplevel

    data = ag.TimeSeriesDataFrame.from_data_frame(
        train.rename(
            columns={"unique_id": "item_id", "ds": "timestamp", "y": "target"}
        )
    )
    models = [
        {
            "seasonal_period": lag,
            "n_jobs": 1,
            "use_fallback_model": False,
            "ag_args": {"name_suffix": f"_lag{lag}"},
        }
        for lag in periods
    ]
    names = {f"SeasonalNaive_lag{k}": f"lag{k}" for k in periods}
    with tempfile.TemporaryDirectory() as folder:
        predictor = ag.TimeSeriesPredictor(
            path=f"{folder}/models",
            prediction_length=split.horizon,
            freq=split.freq,
            eval_metric="MAE",
            quantile_levels=[0.5],
            log_to_file=False,
            verbosity=0,
        )
        predictor.fit(
            data,
            num_val_windows=_WINDOWS,
            val_step_size=split.horizon,
            hyperparameters={"SeasonalNaive": models},
            ensemble_hyperparameters={
                "GreedyEnsemble": {"ensemble_size": _SIZE}
            },
            random_seed=42,
        )
        folds = predictor.backtest_predictions(model=list(names))
        validation = pd.DataFrame(
            {key: pd.concat(folds[name])["mean"] for name, key in names.items()}
        )
        names["WeightedEnsemble"] = "autogluon"
        future = pd.DataFrame(
            {
                key: predictor.predict(data, model=name)["mean"]
                for name, key in names.items()
            }
        )
    return tuple(frame.rename_axis(_KEYS) for frame in (validation, future))


def match(
    native_frames: tuple[pd.DataFrame, pd.DataFrame],
    external_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> pd.DataFrame:
    """Rejects differing grids or base forecasts before comparing ensembles."""
    candidates = native_frames[0].columns
    for left, right in zip(native_frames, external_frames):
        if not left.index.is_unique or not right.index.is_unique:
            raise ValueError("Duplicate prediction key")
        if not left.index.sort_values().equals(right.index.sort_values()):
            raise ValueError("Mismatched prediction grids")
        if not all(np.isfinite(x.to_numpy()).all() for x in (left, right)):
            raise ValueError("Missing or non-finite predictions")
        np.testing.assert_array_equal(
            left[candidates].to_numpy(),
            right.loc[left.index, candidates].to_numpy(),
        )
    return native_frames[1].join(external_frames[1]["autogluon"]).sort_index()


def direction(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Ignores sub-nanounit differences from weighting identical values."""
    delta = values - reference
    return np.where(np.abs(delta) <= 1e-9, 0, np.sign(delta))


def scores(
    split: m4_global.Split,
    history: dict[str, np.ndarray],
    point: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    """Computes paired holdout losses, using only training data for scales."""
    ids = sorted(history)
    dates = pd.date_range(
        start="2020-12-27", periods=split.horizon + 1, freq=split.freq
    )[1:]
    expected = pd.MultiIndex.from_product([ids, dates], names=_KEYS)
    if not point.index.equals(expected) or list(test.index) != ids:
        raise ValueError("Unexpected IDs or forecast dates")
    actual = test.to_numpy()
    if (
        actual.shape != (len(ids), split.horizon)
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Invalid holdout data")
    reference = np.array([history[key][-1] for key in ids])[:, None]
    period = split.period
    scale = np.array(
        [
            np.abs(history[key][period:] - history[key][:-period]).mean()
            for key in ids
        ]
    )
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Seasonal scale must be positive")
    results = []
    for name in point:
        forecast_values = point[name].to_numpy().reshape(actual.shape)
        error = np.abs(forecast_values - actual)
        missed = direction(forecast_values, reference) != direction(
            actual, reference
        )
        results.append(
            pd.DataFrame(
                {
                    "split": split.name,
                    "model": name,
                    "unique_id": ids,
                    "mae": error.mean(axis=1),
                    "mase": error.mean(axis=1) / scale,
                    "misses": missed.sum(axis=1),
                }
            )
        )
    return pd.concat(results, ignore_index=True)


def paired(rows: pd.DataFrame) -> np.ndarray:
    """Bootstraps per-lead minus AutoGluon MASE across whole series."""
    grid = rows.pivot(index="unique_id", columns="model", values="mase")
    delta = (grid["per_lead"] - grid["autogluon"]).to_numpy()
    rng = np.random.default_rng(42)
    means = rng.choice(delta, size=(2000, len(delta))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main() -> None:
    """Freezes all predictions before reading the published holdouts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    frozen = []
    for split, periods in TASKS:
        history = split.history(args.folder)
        train = panel(history, split, periods)
        point = match(
            native(train, split, periods),
            external(train, split, periods),
        )
        frozen.append((split, history, point))
        print(
            f"{split.name} validation and future candidates match", flush=True
        )

    results = []
    for split, history, point in frozen:
        test = m4_global.read(args.folder, f"{split.name}-test")
        rows = scores(split, history, point, test)
        results.append(rows)
        print(split.name)
        print(
            rows.groupby("model").agg(
                {"mae": "mean", "mase": "mean", "misses": "sum"}
            )
        )
        print("Paired MASE difference, 95% interval", paired(rows))
    pd.concat(results, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
