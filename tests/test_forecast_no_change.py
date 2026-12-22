# SPDX-License-Identifier: SUL-1.0
"""Check that luck is not reported as skill over an unchanged value."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _rows(errors, reference=1.0, horizon=1, step=1):
    """Makes one series whose models miss by the given amounts."""
    size = len(next(iter(errors.values())))
    origins = pd.date_range("2025-01-01", periods=size, freq=f"{step}D")
    frames = []
    for model, values in errors.items():
        for lead in range(1, horizon + 1):
            dates = origins + pd.Timedelta(days=lead - 1)
            frames.append(
                pd.DataFrame(
                    {
                        "unique_id": "AAA",
                        "ds": dates,
                        "origin": origins,
                        "horizon": lead,
                        "model": model,
                        "reference": reference,
                        "actual": 0.0,
                        "prediction": values,
                        "available_at": dates + pd.Timedelta(hours=20),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _walks(seed, signal, days=140):
    """Makes price paths whose returns partly repeat when signal is set."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    frames = []
    for name in ("AAA", "BBB", "CCC"):
        noise = rng.normal(0, 0.01, days)
        moves = np.zeros(days)
        for day in range(1, days):
            moves[day] = signal * moves[day - 1] + noise[day]
        price = 100 * np.exp(moves.cumsum())
        frames.append(
            pd.DataFrame({"unique_id": name, "ds": dates, "y": price})
        )
    return pd.concat(frames)


def test_scores_follow_their_definitions():
    rng = np.random.default_rng(2)
    good = rng.uniform(0.2, 0.6, 40)
    bad = rng.uniform(1.1, 1.5, 40)
    report = forecast.compare_no_change(_rows({"bad": bad, "good": good}))
    table = report.table.set_index("model")
    assert list(table.index) == ["good", "bad"]
    assert report.table.index.tolist() == [0, 1]
    assert table.loss["good"] == pytest.approx(good.mean())
    assert table.no_change.tolist() == [1, 1]
    assert table.skill["good"] == pytest.approx(1 - good.mean())
    assert table.status.tolist() == ["better", "worse"]
    assert table.lower["good"] < good.mean() - 1 < table.upper["good"]
    assert (table.p_holm >= table.p_value).all()
    assert report.winners == ("good",)
    assert report.verdict.startswith("good beats the no-change forecast.")
    assert "over 40 forecast dates" in report.verdict
    assert "identical" not in str(report) and "better" in str(report)
    squared = forecast.compare_no_change(
        _rows({"good": good}), metric="mse", models=["good"]
    )
    assert squared.table.loss[0] == pytest.approx((good**2).mean())


def test_a_small_lead_stays_unclear():
    """Errors average 2% less than no change but vary by far more."""
    errors = np.tile([0.48, 1.48, 0.73, 1.23], 10)
    report = forecast.compare_no_change(_rows({"near": errors}))
    assert report.table.skill[0] == pytest.approx(0.02)
    assert report.table.status[0] == "unclear"
    assert not report.winners


def test_random_walks_have_no_winner_but_a_planted_signal_does():
    models = {
        "ridge": forecast.regression(lags=(1, 2), calendar=False),
        "naive": forecast.seasonal(1),
    }
    noise, signal = (
        forecast.compare_no_change(
            forecast.backtest(
                _walks(4, strength), models, horizon=1, windows=40
            )
        )
        for strength in (0.0, 0.7)
    )
    assert noise.winners == ()
    assert noise.verdict.startswith("No model clearly beats the no-change")
    assert "The closest is ridge" in noise.verdict
    assert signal.winners == ("ridge",)
    status = signal.table.set_index("model").status
    assert status["naive"] == "identical"


def test_default_predictor_reports_an_unchanged_value():
    prices = _walks(1, 0.0, days=60)
    predictor = forecast.Predictor(2).fit(prices, windows=3)
    assert "naive" in set(predictor.leaderboard().model)
    report = predictor.compare_no_change()
    assert "3 forecast dates are too few" in report.verdict
    assert set(report.table.status) == {"too_few", "identical"}
    last = prices.groupby("unique_id").y.last()
    future = predictor.predict_panel(prices, models=["naive"])
    np.testing.assert_allclose(future.prediction, future.unique_id.map(last))


def test_returns_compare_with_zero():
    """For a target that is already a change, no change means zero."""
    rows = _rows({"half": np.full(12, 0.5)}).assign(actual=1.0)
    level = forecast.compare_no_change(rows)
    assert np.isnan(level.table.skill[0])
    assert level.table.status[0] == "worse"
    change = forecast.compare_no_change(rows, target="change")
    assert change.table.skill[0] == 0.5
    assert change.table.p_value[0] < 1e-12
    assert change.winners == ("half",)


def test_describes_edge_cases():
    same = _rows({"no_change": np.ones(9)})
    report = forecast.compare_no_change(same)
    assert report.verdict == "Every model repeats the last value."
    both = {"first": np.full(9, 0.1), "second": np.full(9, 0.2)}
    report = forecast.compare_no_change(_rows(both))
    assert report.verdict.endswith("2 models beat it in total.")
    # Five-day forecasts issued daily need more dates to separate luck.
    rows = _rows({"model": np.linspace(0.1, 0.4, 19)}, horizon=5)
    assert forecast.compare_no_change(rows).table.status[0] == "too_few"
    spaced = _rows({"model": np.linspace(0.1, 0.4, 19)}, horizon=5, step=5)
    assert forecast.compare_no_change(spaced).winners == ("model",)


def test_series_can_stop_before_the_last_date():
    rows = _rows({"model": np.linspace(0.1, 0.4, 12)}, horizon=2)
    late = rows["origin"] > rows["origin"].median()
    gone = rows[late].assign(unique_id="gone", prediction=99.0)
    early = rows[~late].assign(unique_id="gone")
    report = forecast.compare_no_change(pd.concat([rows, early]))
    whole = forecast.compare_no_change(rows)
    # Both series have the same losses, so an early end changes nothing.
    pd.testing.assert_frame_equal(report.table, whole.table)
    more = pd.concat([rows, early, gone])
    assert forecast.compare_no_change(more).table["loss"][0] > 10
    other = early.assign(model="other")
    with pytest.raises(ValueError, match="same targets"):
        forecast.compare_no_change(pd.concat([rows, other]))


@pytest.mark.parametrize(
    "change, options, message",
    [
        ({}, {"metric": "rmse"}, "Expected metric"),
        ({}, {"target": "return"}, "Expected target"),
        ({}, {"confidence": 95}, "confidence"),
        ({}, {"models": ["other"]}, "Expected models"),
        ({"sample": 1}, {}, "point forecasts"),
    ],
)
def test_rejects_invalid_options(change, options, message):
    rows = _rows({"model": np.ones(9)}).assign(**change)
    with pytest.raises(ValueError, match=message):
        forecast.compare_no_change(rows, **options)
    with pytest.raises(ValueError, match="with model and reference"):
        forecast.compare_no_change(rows.drop(columns="reference"))
    with pytest.raises(ValueError, match="at least one"):
        forecast.compare_no_change(rows.iloc[:0])
