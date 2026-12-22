# SPDX-License-Identifier: SUL-1.0
"""Measures wrong directions in weekly U.S. gasoline forecasts.

Run from the repository root with Darts' us_gasoline.csv. See
docs/forecast-misses.md for the release calendar and replay instructions.
"""

import argparse
import hashlib
import io
import pathlib

import mlforecast
import numpy as np
import pandas as pd
import reference_models
from sklearn import ensemble

from falak_ml import forecast

_DIGEST = "88247f57ae77f26c56db50ee9c212860f70a2394ac1f75758a8cad56691b9be9"
_FREQ = "W-FRI"
_WEEK = pd.Timedelta(weeks=1)
_LAGS = (1, 2, 3, 4, 51, 52, 53)
_ENDINGS = pd.date_range("2018-01-05", "2020-12-25", freq=_FREQ)


def _data(path: pathlib.Path) -> pd.DataFrame:
    """Dates observations at the decision time before the reporting week."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != _DIGEST:
        raise ValueError("Expected the Darts 0.48.1 us_gasoline.csv snapshot")
    raw = pd.read_csv(io.BytesIO(content))
    ending = pd.to_datetime(raw["Week"], format="%m/%d/%Y")
    data = pd.DataFrame(
        {
            "unique_id": "gasoline",
            "ds": ending - _WEEK,
            "y": raw["Gasoline"],
            "available_at": ending + pd.Timedelta(days=5, hours=16),
        }
    )
    return data.loc[ending <= _ENDINGS[-1]].sort_values("ds")


def _mean(history: pd.DataFrame, future: pd.DataFrame, *, freq: str):
    """Repeats the four-week mean of the single weekly series."""
    if freq != _FREQ or history["unique_id"].nunique() != 1:
        raise ValueError("Expected one Friday series")
    return future[["unique_id", "ds"]].assign(
        prediction=history["y"].tail(4).mean()
    )


def _trees() -> mlforecast.MLForecast:
    """Builds a fresh MLForecast regressor with short and annual lags."""
    forest = ensemble.ExtraTreesRegressor(
        n_estimators=32, min_samples_leaf=5, n_jobs=1, random_state=42
    )
    return mlforecast.MLForecast(
        models={"forest": forest}, freq=_FREQ, lags=list(_LAGS)
    )


def _models():
    """Defines the same six base forecasts for both selection rules."""
    return {
        "annual": forecast.seasonal(52),
        "mean4": _mean,
        "Darts": reference_models.darts_model(),
        "MLForecast": reference_models.mlforecast_model(_trees),
        "direct": forecast.regression(
            strategy="direct", lags=_LAGS, windows=(4, 13)
        ),
        "classifier": forecast.direction_model(),
    }


def _run(data: pd.DataFrame, direction: bool) -> pd.DataFrame:
    """Starts with 52 weeks of selection history before the scored weeks."""
    result = forecast.run(
        data,
        _models(),
        horizon=1,
        windows=52 + len(_ENDINGS),
        freq=_FREQ,
        max_history=520,
        level=None,
        direction=direction,
    )
    name = "auto_direction" if direction else "auto_mae"
    return result.backtest.replace({"model": {"auto": name}})


def _choices(rows: pd.DataFrame, names: list[str], direction: bool, lag: int):
    """Rebuilds selections using the label delay in this replay."""
    matrix = rows.pivot(index="ds", columns="model", values="prediction")[names]
    week = rows.loc[rows["model"] == "annual"].set_index("ds")
    errors = matrix.sub(week["actual"], axis=0).abs()
    losses = errors.cumsum().shift(lag, fill_value=0)
    if direction:
        predicted = np.sign(matrix.sub(week["reference"], axis=0))
        actual = np.sign(week["actual"] - week["reference"])
        wrong = predicted.ne(actual, axis=0)
        totals = wrong.cumsum().shift(lag, fill_value=0)
        losses = losses.where(totals.eq(totals.min(axis=1), axis=0))
    winners = losses.idxmin(axis=1)
    values = matrix.to_numpy()[
        np.arange(len(matrix)), matrix.columns.get_indexer(winners)
    ]
    return winners.to_numpy(), values


def _replay(data: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Checks that only the selection procedure differs for common models."""
    default = _run(data, False)
    directional = _run(data, True)
    base = [*_models(), "ensemble"]
    left, right = (
        rows.pivot(index="ds", columns="model", values="prediction")
        for rows in (default, directional)
    )
    pd.testing.assert_frame_equal(left[base], right[base], check_exact=True)
    mae = default.loc[default["model"] == "auto_mae"].sort_values("ds")
    signs = directional.loc[directional["model"] == "auto_direction"]
    for selected, names, direction in (
        (mae, base, False),
        (signs.sort_values("ds"), [*base, "vote"], True),
    ):
        winners, values = _choices(directional, names, direction, lag)
        np.testing.assert_array_equal(selected["selected_model"], winners)
        np.testing.assert_array_equal(selected["prediction"], values)

    # Isolate the scoring rule by giving MAE access to the vote as well.
    winners, values = _choices(directional, [*base, "vote"], False, lag)
    matched = mae.assign(
        model="mae_with_vote", selected_model=winners, prediction=values
    )
    rows = pd.concat([directional, mae, matched], ignore_index=True)
    rows["week_ending"] = rows["ds"] + _WEEK
    return rows.loc[rows["week_ending"].isin(_ENDINGS)].copy()


def _check(data: pd.DataFrame, frame: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Reconstructs target alignment, last releases and signs independently."""
    counts = data.set_index("ds")["y"]
    starts = frame["ds"]
    np.testing.assert_array_equal(frame["origin"], starts)
    np.testing.assert_array_equal(frame["train_end"], starts - lag * _WEEK)
    np.testing.assert_array_equal(
        frame["available_at"],
        starts + lag * _WEEK - pd.Timedelta(days=1, hours=8),
    )
    np.testing.assert_array_equal(frame["n_train"], 520)
    np.testing.assert_array_equal(frame["bridge"], lag - 1)
    np.testing.assert_array_equal(frame["horizon"], 1)
    np.testing.assert_array_equal(frame["actual"], counts.loc[starts])
    np.testing.assert_array_equal(
        frame["reference"], counts.loc[starts - lag * _WEEK]
    )
    grid = frame.pivot(
        index="week_ending", columns="model", values="prediction"
    )
    base = list(_models())
    extras = ["auto_direction", "auto_mae", "ensemble", "vote", "mae_with_vote"]
    np.testing.assert_array_equal(grid.columns, sorted(base + extras))
    np.testing.assert_array_equal(grid.index, _ENDINGS)
    np.testing.assert_equal(np.isfinite(grid.to_numpy()).all(), True)
    np.testing.assert_array_equal(
        grid["annual"], counts.loc[_ENDINGS - 53 * _WEEK]
    )
    np.testing.assert_allclose(grid["ensemble"], grid[base].mean(axis=1))
    actual = np.sign(frame["actual"] - frame["reference"])
    predicted = np.sign(frame["prediction"] - frame["reference"])
    return frame.assign(missed=actual != predicted)


def _report(rows: pd.DataFrame) -> None:
    """Cross-checks scores and estimates paired differences in miss rates."""
    scores = forecast.scores(rows, direction=True).set_index("model")
    misses = rows.pivot(
        index="week_ending", columns="model", values="missed"
    ).astype(int)
    rates = misses[scores.index].mean()
    np.testing.assert_array_equal(scores["n"], len(_ENDINGS))
    np.testing.assert_array_equal(
        scores["n_misses"], misses[scores.index].sum()
    )
    np.testing.assert_allclose(scores["miss_rate"], rates)
    np.testing.assert_allclose(scores["direction_accuracy"], 1 - rates)
    actuals = rows.loc[rows["model"] == "annual"]
    changes = actuals["actual"] - actuals["reference"]
    print(
        f"Always up misses {(changes <= 0).sum()}, "
        f"always down misses {(changes >= 0).sum()}"
    )
    columns = ["n", "n_misses", "miss_rate", "direction_accuracy", "mae"]
    print(scores[columns].sort_values(["miss_rate", "mae"]).to_string())

    # Resample the same 13-week stretches for both members of each pair.
    rng = np.random.default_rng(42)
    starts = rng.integers(len(misses), size=(5000, len(misses) // 13, 1))
    offsets = (starts + np.arange(13)) % len(misses)
    for name in ("auto_mae", "mae_with_vote", "annual"):
        gap = 100 * (misses["auto_direction"] - misses[name]).to_numpy()
        sample = gap[offsets].mean(axis=(1, 2))
        low, high = np.quantile(sample, [0.025, 0.975])
        print(
            f"auto_direction minus {name}, percentage points "
            f"{gap.mean():+.2f} [{low:+.2f}, {high:+.2f}]"
        )


def main() -> None:
    """Replays weekly releases and optionally writes the scored forecasts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=pathlib.Path)
    parser.add_argument("--predictions", type=pathlib.Path)
    parser.add_argument(
        "--extra-week",
        action="store_true",
        help="Delay every report by seven more days.",
    )
    args = parser.parse_args()
    data = _data(args.csv)
    lag = 2
    if args.extra_week:
        data["available_at"] += _WEEK
        lag += 1
    rows = _check(data, _replay(data, lag), lag)
    _report(rows)
    if args.predictions is not None:
        rows.to_csv(args.predictions, index=False)


if __name__ == "__main__":
    main()
