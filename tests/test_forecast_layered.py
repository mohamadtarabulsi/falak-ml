# SPDX-License-Identifier: SUL-1.0
"""Verifies multistep quantile stacks on known solutions and real forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.layered import layered_quantiles


def _constant(value):
    def prediction(history, future, *, freq):
        assert freq == "D" and history["ds"].max() < future["ds"].min()
        return pd.concat(
            [
                future.assign(quantile=q, prediction=value + offset)
                for q, offset in ((0.9, 1), (0.1, -1), (0.5, 0))
            ]
        )

    return prediction


@pytest.fixture(scope="module", name="forecasts")
def _forecasts():
    dates = pd.date_range("2025-01-01", periods=30)
    observed = pd.concat(
        [
            pd.DataFrame({"ds": dates, "y": y, "unique_id": name})
            for name, y in (("east", 1.0), ("west", 3.0))
        ],
        ignore_index=True,
    )
    models = {"low": _constant(0.0), "high": _constant(4.0)}
    past = forecast.probabilistic(
        observed, models, horizon=2, windows=11, step=1
    )
    future = forecast.probabilistic(observed, models, horizon=2)
    return past, future


def test_separate_series_weights_and_lead_specific_stack(forecasts):
    """The two series need different convex combinations at the same lead."""
    past, future = forecasts
    result = layered_quantiles(
        past.sample(frac=1, random_state=11),
        future.iloc[::-1],
    )
    assert (
        result.schedule.eligible.tolist()
        == ([True] * 3 + [False]) * 2 + [True] * 3
    )
    table = result.fits
    intermediate = table[table.member == "high"]
    for model in ("layer_greedy", "layer_linear"):
        weights = intermediate[intermediate.model == model]
        np.testing.assert_allclose(weights.weight, [0.25, 0.75])
    final = table[table.model == "layered"]
    learned = final[final.member.isin(("layer_greedy", "layer_linear"))]
    np.testing.assert_allclose(learned.groupby("horizon").weight.sum(), [1, 1])
    for frame in (result.future, result.backtest):
        east = frame.unique_id.eq("east")
        expected = np.where(east, 1.0, 3.0) + (frame["quantile"] - 0.5) * 2.5
        np.testing.assert_allclose(frame.prediction, expected, atol=1e-12)
    board = result.leaderboard
    assert board.n.eq(12).all()
    np.testing.assert_allclose(
        board[board.model == "layered"].pinball, [0.1, 0.0, 0.1], atol=1e-12
    )
    assert board[board.model == "layer_mean"].pinball.mean() > 0.2
    pd.testing.assert_frame_equal(result.future, result.apply(future))


def test_expired_or_unreleased_values_cannot_influence_fits(forecasts):
    """Withhold a release at exactly each boundary, including live scoring."""
    past, future = forecasts
    dates = sorted(past.origin.unique())
    delayed = past.copy()
    for day, cutoff in (
        (dates[2], dates[4]),
        (dates[6], dates[8]),
        (dates[10], future.origin.min()),
    ):
        # This date also appears as the second lead at the preceding origin.
        west = delayed.ds.eq(day) & delayed.unique_id.eq("west")
        delayed.loc[west, "available_at"] = cutoff
    result = layered_quantiles(delayed, future)
    released = result.schedule[result.schedule.eligible]
    assert released.origin.tolist() == [
        pd.Timestamp(dates[i]) for i in (0, 4, 8)
    ]
    assert result.leaderboard.n.eq(4).all()
    assert result.backtest.origin.eq(dates[8]).all()
    altered = delayed.copy()
    skipped = altered.ds.isin([dates[i] for i in (2, 6, 10)])
    held = altered.ds >= dates[8]
    altered.loc[skipped | held, "actual"] += 1e5
    replay = layered_quantiles(altered, future)
    pd.testing.assert_frame_equal(result.fits, replay.fits)
    pd.testing.assert_frame_equal(result.future, replay.future)
    assert replay.leaderboard.pinball.min() > 9000


def test_greedy_stops_at_best_prefix_and_honors_order(forecasts):
    past, future = forecasts
    # Either candidate is best alone. Their average is optimal at step two.
    table = layered_quantiles(
        past.assign(actual=2),
        future,
        candidates=["low", "high"],
        ensemble_size=3,
        first_by=(),
        by=(),
    ).fits
    np.testing.assert_allclose(
        table[table.model == "layer_greedy"].weight, [0.5, 0.5]
    )
    for order in (["low", "high"], ["high", "low"]):
        table = layered_quantiles(
            past.assign(actual=2),
            future,
            candidates=order,
            ensemble_size=1,
            first_by=(),
        ).fits
        chosen = table[(table.model == "layer_greedy") & (table.weight == 1)]
        assert chosen.member.tolist() == order[:1]


def test_nonlinear_median_and_independent_scoring(forecasts):
    def expand(frame):
        low = frame[frame.model == "low"].copy()
        return pd.concat(
            [frame, low.assign(model="mid", prediction=low.prediction + 1.5)]
        )

    past, future = forecasts
    result = layered_quantiles(expand(past), expand(future))
    board = result.leaderboard
    observed = result.backtest
    errors = observed.actual - observed.prediction
    q = observed["quantile"]
    loss = np.maximum(q * errors, (q - 1) * errors)
    np.testing.assert_allclose(
        board[board.model == "layered"].pinball, loss.groupby(q).mean()
    )
    np.testing.assert_allclose(
        board[board.model == "mid"].pinball,
        board[board.model == "layer_median"].pinball,
    )


def test_apply_guards_and_transfer(forecasts):
    past, future = forecasts
    result = layered_quantiles(past, future)
    different = future.replace({"unique_id": {"east": "north"}})
    with pytest.raises(ValueError, match="No fitted weights"):
        result.apply(different)
    with pytest.raises(ValueError, match="quantile levels"):
        result.apply(future[future["quantile"] != 0.9])
    previous = past[past.origin == past.origin.max()]
    with pytest.raises(ValueError, match="precedes"):
        result.apply(previous)
    shared = layered_quantiles(past, future, first_by=())
    tomorrow = different.copy()
    tomorrow["origin"] += pd.Timedelta(days=1)
    tomorrow["ds"] += pd.Timedelta(days=1)
    assert set(shared.apply(tomorrow).unique_id) == {"north", "west"}


@pytest.mark.parametrize(
    "options, message",
    [
        ({"windows": (8,)}, "two training"),
        ({"windows": (0, 1)}, "positive integer"),
        ({"windows": (4, 7)}, "Reserve"),
        ({"windows": (1, 3)}, "released windows in first"),
        ({"windows": (3, 1)}, "released windows in second"),
        ({"first_by": ("ds",)}, "Group by"),
        ({"by": ["actual"]}, "Group by"),
        ({"ensemble_size": True}, "positive integer"),
    ],
)
def test_invalid_options(forecasts, options, message):
    with pytest.raises(ValueError, match=message):
        layered_quantiles(*forecasts, **options)


def test_rejects_bad_data_and_unreleased_holdout(forecasts):
    past, future = forecasts
    with pytest.raises(ValueError, match="historical"):
        layered_quantiles(None, future)
    invalid = {"model": {"low": "layer_greedy"}}
    with pytest.raises(ValueError, match="Reserved"):
        layered_quantiles(past.replace(invalid), future.replace(invalid))
    out = past.copy()
    out.loc[out.origin >= sorted(out.origin.unique())[8], "available_at"] = (
        future.origin.min()
    )
    dates = out.ds.isin(out.loc[out.available_at == future.origin.min(), "ds"])
    out.loc[dates, "available_at"] = future.origin.min()
    with pytest.raises(ValueError, match="released windows in holdout"):
        layered_quantiles(out, future)
