# SPDX-License-Identifier: SUL-1.0
"""Exercises nested validation and publication gaps for FourTheta."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import panel, runner
from falak_ml.forecast.four_theta import four_theta
from falak_ml.forecast.theta_selection import select_four_theta


def _data(values):
    return pd.DataFrame(
        dict(
            unique_id="a",
            ds=pd.date_range("2025-01-01", periods=len(values)),
            y=values,
        )
    )


def _window(frame, horizon=2):
    data = panel.prepare(frame, freq="D")
    return data.window(data.next_date, horizon, include_releases=True)


@pytest.mark.parametrize("metric", ["mae", "rmse"])
def test_all_scores_match_independent_fits(metric):
    """Refits the fixed recipe on overlapping validation origins."""
    frame = _data(30 + 2 * np.sin(np.arange(24)) + np.arange(24) / 20)
    model = select_four_theta(
        period=4, metric=metric, alpha=0.7, windows=3, step=1
    )
    history, future = _window(frame)
    scores = model.scores(history, future, freq="D")
    assert len(scores) == 27
    assert scores.score.is_monotonic_increasing
    assert scores["rank"].tolist() == list(range(1, 28))
    for row in scores.itertuples():
        fixed = four_theta(
            theta=row.theta,
            trend=row.trend,
            seasonality=row.seasonality,
            combination=row.combination,
            alpha=0.7,
            period=4,
        )
        errors = []
        for origin in range(20, 23):
            forecast = fixed(*_window(frame.iloc[:origin]), freq="D")
            actual = frame.y.iloc[origin : origin + 2].to_numpy()
            errors.extend(forecast.prediction.to_numpy() - actual)
        expected = (
            np.abs(errors).mean()
            if metric == "mae"
            else np.sqrt(np.square(errors).mean())
        )
        assert row.score == pytest.approx(expected)
        if row.rank == 1:
            pd.testing.assert_frame_equal(
                model(history, future, freq="D"),
                fixed(history, future, freq="D"),
            )


def test_distinct_trends_selected_and_refit_per_series():
    time = np.arange(1, 22)
    linear = _data(-20 + 2 * time)
    growth = _data(1.25**time).assign(unique_id="b")
    history = pd.concat([linear, growth])
    _, future = _window(history)
    history = history.sample(frac=1, random_state=3)
    future = future.iloc[::-1]
    model = select_four_theta(period=1, thetas=(0, 1, 2))
    scores = model.scores(history, future, freq="D")
    winners = scores[scores["rank"] == 1]
    assert winners.trend.tolist() == ["linear", "exponential"]
    assert winners.theta.tolist() == [0, 0]
    actual = model(history, future, freq="D")
    np.testing.assert_allclose(actual.prediction, [1.25**23, 1.25**22, 26, 24])


def test_delayed_ties_and_interior_gap_use_common_history():
    """A late publication in B also limits A at each validation origin."""
    frame = _data(np.arange(1.0, 15))
    frame["available_at"] = frame.ds + pd.Timedelta(days=2)
    extra = frame.assign(unique_id="b", y=frame.y * 10)
    # At the inner origins on Jan 9 and Jan 11 the Jan 4 delay cuts
    # both histories back to Jan 3. The Jan 11 report arrives exactly
    # at the second origin and remains unavailable until a later origin.
    extra.loc[3, "available_at"] = pd.Timestamp("2025-01-11")
    data = pd.concat([frame, extra], ignore_index=True)
    history, future = _window(data)
    assert len(future) == 8
    model = select_four_theta(period=1, thetas=(1,), windows=2, alpha=1)
    scores = model.scores(history, future, freq="D")
    # Last published value is 3. Validate Jan 9 to Jan 12, two per window.
    np.testing.assert_allclose(scores.score, [7.5, 75])
    direct = data[data.ds <= frame.ds[11]]
    direct = direct.sample(frac=1, random_state=7)
    pd.testing.assert_frame_equal(
        scores, model.scores(direct, future, freq="D")
    )
    forecast = runner.predict(data, {"search": model}, horizon=2)
    np.testing.assert_allclose(forecast.prediction, [12, 12, 120, 120])


def test_outer_validation_does_not_reuse_pending_labels():
    frame = _data(np.tile([19, 22, 17, 15], 10))
    frame["available_at"] = frame.ds + pd.Timedelta(days=3)
    model = select_four_theta(period=4, alpha=0.5)

    def evaluate(data):
        return runner.backtest(data, {"search": model}, horizon=2, windows=1)

    baseline = evaluate(frame)
    poisoned = frame.copy()
    poisoned.loc[35:, "y"] = 10000
    changed = evaluate(poisoned)
    np.testing.assert_allclose(baseline.prediction, [17, 15])
    np.testing.assert_allclose(changed.prediction, baseline.prediction)
    assert not baseline.actual.equals(changed.actual)


def test_invalid_candidates_removed_without_skipping_folds():
    model = select_four_theta(period=5, windows=2)
    history, future = _window(_data(np.zeros(12)))
    scores = model.scores(history, future, freq="D")
    assert scores.theta.tolist() == [1, 2, 3]
    assert set(scores.seasonality) == {"none"}
    assert set(scores.combination) == {"additive"}
    assert set(scores.trend) == {"linear"}
    np.testing.assert_array_equal(
        model(history, future, freq="D").prediction, 0
    )


def test_inference_and_tie_breaking():
    model = select_four_theta(thetas=(3, 2, 1))
    history, future = _window(_data([1.0] * 21))
    scores = model.scores(history, future, freq="D")
    assert scores.theta.iloc[0] == 3
    assert scores.score.iloc[0] == 0


@pytest.mark.parametrize(
    "options",
    [
        {"metric": "mape"},
        {"thetas": ()},
        {"thetas": (1, 1.0)},
        {"thetas": (np.nan,)},
        {"thetas": -1},
        {"thetas": np.ones((1, 2))},
        {"alpha": 1.1},
        {"step": False},
        {"windows": 0},
        {"period": -1},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        select_four_theta(**options)


def test_bad_or_missing_releases():
    history = _data(np.arange(12))
    _, future = _window(history)
    model = select_four_theta()
    releases = history.ds.copy()
    releases.iloc[0] = history.ds.iloc[-1]
    with pytest.raises(ValueError, match="No released history"):
        model(history.assign(available_at=releases), future, freq="D")
    history.attrs["forecast_releases"] = tuple(releases)
    with pytest.raises(ValueError, match="one source"):
        model(history.assign(available_at=releases), future, freq="D")
    for malformed in (
        (pd.NaT,) * len(history),
        tuple(history.ds)[:-1],
        tuple(history.ds - pd.Timedelta(days=1)),
        tuple(history.ds + pd.Timedelta(days=1)),
    ):
        history.attrs["forecast_releases"] = malformed
        with pytest.raises(ValueError, match="release dates"):
            model(history, future, freq="D")


def test_origin_and_training_limits():
    history, future = _window(_data(np.arange(6)))
    model = select_four_theta()
    with pytest.raises(ValueError, match="Insufficient history"):
        model(history, future, freq="D")
    future.attrs["forecast_origin"] = history.ds.iloc[0]
    with pytest.raises(ValueError, match="forecast_origin"):
        model(history, future, freq="D")


def test_all_candidates_invalid():
    history, future = _window(_data([-1.0, 9.0] * 5))
    model = select_four_theta(thetas=(1e308,), normalize=False, period=1)
    with pytest.raises(ValueError, match="No valid"):
        model(history, future, freq="D")
