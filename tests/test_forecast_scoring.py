# SPDX-License-Identifier: SUL-1.0
"""Tests forecast scores and release-aware calibration against direct fits."""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import scoring


def _history(size: int = 10) -> pd.DataFrame:
    """Returns forecasts whose absolute errors equal their row numbers."""
    times = pd.date_range("2025-01-01", periods=size)
    return pd.DataFrame(
        {
            "model": "forest",
            "unique_id": "east",
            "horizon": 1,
            "origin": times,
            "ds": times,
            "available_at": times,
            "actual": -np.arange(size, dtype=float),
            "prediction": 0.0,
        }
    )


def test_strict_release_cutoff_and_finite_sample_rank() -> None:
    """The ninth earlier observation supports a 90 percent interval."""
    source = _history()
    result = scoring.intervals(source, source)
    assert result.n_calibration.tolist() == list(range(10))
    assert result.lower.isna().tolist() == [True] * 9 + [False]
    assert result.upper.isna().tolist() == [True] * 9 + [False]
    assert result.lower.iloc[-1] == -8
    assert result.upper.iloc[-1] == 8
    pd.testing.assert_frame_equal(source, _history())
    source.loc[9, "actual"] = -1000000
    changed = scoring.intervals(source, source)
    pd.testing.assert_frame_equal(
        result[["lower", "upper"]], changed[["lower", "upper"]]
    )


def test_rank_on_a_decimal_boundary() -> None:
    """Rounding a decimal level in binary must not skip an order statistic."""
    source = _history(100)
    result = scoring.intervals(source, source.tail(1), level=0.07)
    assert result.upper.item() == 6.0


def test_future_window_tracks_releases_and_respects_series() -> None:
    """A late release displaces an earlier one, breaking ties by origin."""
    source = _history(5)
    source.loc[0, "available_at"] = source.ds.iloc[3]
    source.loc[3, "actual"] = 42
    source.loc[4, "available_at"] = source.ds.iloc[4] + pd.Timedelta(
        1, unit="D"
    )
    targets = _history(6).tail(1).drop(columns=["actual", "available_at"])
    future = pd.concat(
        [
            targets,
            targets.assign(model="ridge"),
            targets.assign(unique_id="west"),
            targets.assign(horizon=2),
        ]
    )
    result = scoring.intervals(
        source.iloc[::-1], future, level=0.5, window=np.int64(1)
    )
    assert result.n_calibration.tolist() == [1, 0, 0, 0]
    assert result.lower.iloc[0] == -42
    assert result.upper.iloc[0] == 42
    assert result.lower.iloc[1:].isna().all()
    assert result.upper.iloc[1:].isna().all()
    pd.testing.assert_frame_equal(result[future.columns], future)


@pytest.mark.parametrize("window", [None, 1, 5, 2**80])
def test_replay_matches_independent_fits(window) -> None:
    """Randomly ordered panels reproduce one full recalibration per origin."""
    random = np.random.default_rng(14)
    frames = []
    for model, series, horizon in itertools.product("ab", [1, 2], [1, 4]):
        rows = _history(21)
        dates = rows.origin + pd.Timedelta(horizon - 1, unit="D")
        frames.append(
            rows.assign(
                model=model,
                unique_id=series,
                horizon=horizon,
                ds=dates,
                available_at=dates
                + pd.to_timedelta(random.integers(0, 7, len(rows)), unit="D"),
                actual=random.integers(-20, 21, len(rows)),
                prediction=random.integers(-5, 6, len(rows)),
            )
        )
    history = pd.concat(frames).sample(frac=1, random_state=20)
    history.index.name = "model"
    targets = history.sample(frac=0.9, random_state=11)
    result = scoring.intervals(history, targets, level=0.75, window=window)
    pd.testing.assert_frame_equal(result[targets.columns], targets)
    for row in result.itertuples():
        available = history[
            (history.model == row.model)
            & (history.unique_id == row.unique_id)
            & (history.horizon == row.horizon)
            & (history.origin < row.origin)
            & (history.available_at < row.origin)
        ].sort_values(["available_at", "origin"])
        errors = sorted(
            abs(item.prediction - item.actual)
            for item in list(available.itertuples())[
                -(window or len(history)) :
            ]
        )
        assert row.n_calibration == len(errors)
        rank = math.ceil(0.75 * (len(errors) + 1))
        if rank > len(errors):
            assert np.isnan(row.lower) and np.isnan(row.upper)
        else:
            assert row.lower == row.prediction - errors[rank - 1]
            assert row.upper == row.prediction + errors[rank - 1]


def test_empty_history_and_targets() -> None:
    """A cold start supplies no interval, and empty targets stay empty."""
    frame = _history()
    empty = pd.DataFrame(columns=frame.columns)
    result = scoring.intervals(empty, frame)
    assert result.n_calibration.eq(0).all()
    assert result[["lower", "upper"]].isna().all().all()
    assert scoring.intervals(frame, empty).empty


def test_group_scores_use_forecast_rows_and_only_complete_intervals() -> None:
    """Check signed bias, magnitude-weighted errors and inclusive endpoints."""
    frame = pd.DataFrame(
        {
            "model": ["a", "a", "a", "b"],
            "unique_id": [1, 1, 2, 2],
            "horizon": [1, 1, 2, 1],
            "actual": [2, -4, 0, 0],
            "prediction": [1, -2, 3, 0],
            "lower": [1, -3, np.nan, 0],
            "upper": [2, -1, np.nan, 0],
        },
        index=[1, 1, 0, 1],
    )
    overall = scoring.scores(frame).set_index("model")
    assert overall.loc["a"].to_dict() == pytest.approx(
        dict(
            n=3,
            mae=2,
            rmse=math.sqrt(14 / 3),
            wape=1,
            bias=4 / 3,
            n_intervals=2,
            coverage=0.5,
            mean_width=1.5,
        )
    )
    assert np.isnan(overall.loc["b", "wape"])
    assert overall.loc["b", "coverage"] == 1.0
    assert overall.loc["b", "mean_width"] == 0
    groups = scoring.scores(frame, by=("horizon", "unique_id"))
    assert len(groups) == 3
    split = groups.set_index(["model", "horizon", "unique_id"])
    assert split.loc[("a", 1, 1), "wape"] == pytest.approx(0.5)
    assert split.loc[("a", 2, 2), "n_intervals"] == 0
    assert np.isnan(split.loc[("a", 2, 2), "coverage"])
    assert np.isnan(split.loc[("a", 2, 2), "mean_width"])


def test_scores_without_intervals_and_large_residuals() -> None:
    """RMSE remains finite when direct squaring would overflow."""
    frame = _history(2).assign(
        actual=[1e300, -1e300], prediction=[2e300, -2e300]
    )
    result = scoring.scores(frame, by="horizon")
    assert result.mae.item() == result.rmse.item() == 1e300
    assert result.wape.item() == 1
    assert result.bias.item() == result.n_intervals.item() == 0
    assert result[["coverage", "mean_width"]].isna().all().all()


def test_wape_uses_ratios_even_when_means_round_to_zero() -> None:
    """Tiny but nonzero actuals still have a well-defined relative error."""
    frame = _history(2).assign(actual=[0.0, np.nextafter(0, 1)])
    assert scoring.scores(frame).wape.item() == 1.0


def test_different_datetime_units_use_the_same_cutoff() -> None:
    """Microsecond target origins must align with nanosecond release times."""
    frame = _history()
    targets = frame.tail(1).assign(origin=frame.tail(1).origin.dt.as_unit("us"))
    result = scoring.intervals(frame, targets)
    assert result.n_calibration.item() == 9
    assert result.upper.item() == 8


@pytest.mark.parametrize("level", [0.0, 1.0, np.nan, np.inf, "0.9", True])
def test_invalid_level(level) -> None:
    with pytest.raises(ValueError, match="level"):
        scoring.intervals(_history(), _history(), level=level)


@pytest.mark.parametrize("window", [0, -1, 1.5, True, np.timedelta64(1, "D")])
def test_invalid_window(window) -> None:
    with pytest.raises(ValueError, match="window"):
        scoring.intervals(_history(), _history(), window=window)


@pytest.mark.parametrize(
    "bad",
    [
        _history().drop(columns="available_at"),
        _history().assign(ds=pd.NaT),
        _history().assign(ds="2026-01-01"),
        _history().assign(ds=_history().ds.dt.tz_localize("UTC")),
        _history().assign(origin=_history().ds + pd.Timedelta(1, unit="D")),
        _history().assign(available_at=pd.Timestamp("2024-01-01")),
        _history().assign(horizon=0),
        _history().assign(horizon=1.0),
        _history().assign(unique_id=" "),
        _history().assign(unique_id=True),
        _history().assign(model=3),
        _history().assign(actual=np.inf),
        _history().assign(prediction=True),
        pd.concat([_history(), _history()]),
    ],
)
def test_invalid_history(bad) -> None:
    with pytest.raises(ValueError):
        scoring.intervals(bad, _history())


@pytest.mark.parametrize("by", [None, ("model",), ("n",), ("x",), (3,)])
def test_invalid_groups(by) -> None:
    with pytest.raises(ValueError):
        scoring.scores(_history(), by=by)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        _history(0),
        _history().assign(lower=0),
        _history().assign(upper=1, lower=np.nan),
        _history().assign(upper=np.inf, lower=0),
        _history().assign(upper=1, lower=2),
        _history().assign(prediction=-1e308, actual=1e308),
        _history().assign(upper=1e308, lower=-1e308),
        _history().assign(prediction=2**53 + 1),
        pd.concat([_history(), _history()], axis=1),
    ],
)
def test_invalid_scores(bad) -> None:
    with pytest.raises(ValueError):
        scoring.scores(bad)


def test_bounds_overflow() -> None:
    with pytest.raises(ValueError, match="bounds"):
        scoring.intervals(
            _history().assign(actual=1e308), _history().assign(prediction=1e308)
        )
