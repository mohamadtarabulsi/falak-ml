# SPDX-License-Identifier: SUL-1.0
"""Checks replay forecasts and scoring against independent rolling updates."""

import time

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.predictor_replay import (
    predictor_leaderboard,
    replay_predictor,
)

pytest.importorskip("sklearn")

_DAY = pd.Timedelta(1, "D")


def _split():
    """Builds two stores with different opening dates and a shared end."""
    dates = pd.date_range("2025-01-01", periods=62)
    index = np.arange(len(dates))
    panel = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": dates,
                    "y": (i + 2) * np.sin(index / 4) + index / 10,
                }
            ).iloc[i * 7 :]
            for i, key in enumerate(("001", "NA"))
        ],
        ignore_index=True,
    )
    return panel[panel.ds < dates[54]], panel[panel.ds >= dates[54]]


@pytest.fixture(scope="module", name="fitted")
def _fitted():
    train, _ = _split()
    return forecast.Predictor(3).fit(train, windows=2)


def test_local_models_advance_between_windows():
    """Compares each window with an updated copy of the predictor."""
    train, fresh = _split()
    model = forecast.Predictor(3).fit(train, preset="fast", windows=2)
    rows = replay_predictor(model, fresh, windows=2)
    origins = rows["origin"].unique()
    assert len(origins) == 2
    for origin in origins:
        known = fresh[(fresh.ds >= model.origin) & (fresh.ds < origin)]
        if len(known):
            model.update(known)
        for name, issued in rows[rows.origin == origin].groupby("model"):
            expected = model.predict(model=name)
            np.testing.assert_allclose(
                issued["prediction"], expected["prediction"]
            )


def test_overlapping_windows_match_manual_updates_after_restore(
    fitted, tmp_path
):
    """Verifies individual candidates, the frozen blend and every reference."""
    _, fresh = _split()
    saved = tmp_path / "predictor.fv"
    fitted.save(saved)
    model = forecast.Predictor.load(saved)
    path = tmp_path / "fresh.csv"
    fresh.sample(frac=1.0, random_state=31).to_csv(path, index=False)
    before = model.predict()
    rows = replay_predictor(model, path, step=1)
    pd.testing.assert_frame_equal(before, model.predict())
    assert len(rows) == 6 * 3 * 2 * 5
    assert rows.origin.is_monotonic_increasing
    for origin, block in rows.groupby("origin"):
        assert origin == model.origin
        for name in model.model_names:
            expected = model.predict(model=name)
            actual = block[block.model == name].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                actual[expected.columns], expected, check_dtype=False
            )
            truth = fresh.set_index(["unique_id", "ds"]).y
            keys = pd.MultiIndex.from_frame(actual[["unique_id", "ds"]])
            np.testing.assert_allclose(actual.actual, truth.loc[keys])
        model.update(fresh[fresh.ds == origin])


def test_leaderboard_frozen_validation_and_fresh_scores(fitted):
    """Checks the validation report against stored and fresh one-shot scores."""
    _, fresh = _split()
    report = predictor_leaderboard(fitted, extra_info=True)
    assert not any(key.startswith("test_") for key in report)
    assert report.model.tolist() == fitted.leaderboard().model.tolist()
    assert {"estimator", "strategy", "weight", "refit_seconds"} <= set(report)
    first = fresh[fresh.ds < fitted.origin + 3 * _DAY]
    actual = predictor_leaderboard(fitted, first)
    expected = fitted.evaluate(first)
    assert expected.model.tolist() == actual.model.tolist()
    for metric in ("mae", "loss", "score", "direction_accuracy"):
        np.testing.assert_allclose(actual[f"test_{metric}"], expected[metric])
        np.testing.assert_allclose(
            report[f"validation_{metric}"], fitted.leaderboard()[metric]
        )
    assert (actual.test_n == 6).all()


def test_replay_end_alignment_and_custom_origins(fitted):
    """Compares dates, per-ID cutoffs and defaults on a partly filled window."""
    _, fresh = _split()
    origins = [fitted.origin + offset * _DAY for offset in (2, 5)]
    pairs = pd.MultiIndex.from_product(
        [["NA", "001"], origins], names=["unique_id", "origin"]
    ).to_frame(index=False)
    rows = replay_predictor(fitted, fresh, models="ensemble")
    assert list(rows.origin.unique()) == origins
    assert set(rows.model) == {"ensemble"}
    for dates in (pairs, origins[::-1]):
        actual = replay_predictor(
            fitted, fresh, models=["ensemble"], cutoffs=dates
        )
        pd.testing.assert_frame_equal(rows, actual)
    one = replay_predictor(fitted, fresh, models="ensemble", windows=1)
    pd.testing.assert_frame_equal(one, rows.iloc[6:].reset_index(drop=True))


def test_no_label_or_unreleased_observation_influence(fitted):
    """Distinguishes the forecast horizon from its already observed prefix."""
    _, fresh = _split()
    before = fitted.predict()
    fresh = fresh.assign(available_at=fresh.ds)
    first = fresh.ds == fitted.origin
    fresh.loc[first, "available_at"] = fitted.origin + _DAY
    later = fresh.ds >= fitted.origin + 2 * _DAY
    fresh.loc[later, "y"] = 99_999
    fresh.loc[later, "available_at"] = fresh.ds.max() + 100 * _DAY
    with pytest.raises(ValueError, match="available|released|published"):
        replay_predictor(fitted, fresh, step=1)
    rows = replay_predictor(
        fitted,
        fresh,
        models="ensemble",
        cutoffs=[fitted.origin, fitted.origin + 2 * _DAY],
    )
    np.testing.assert_allclose(rows.iloc[:6].prediction, before.prediction)
    assert (rows.iloc[6:].actual == 99_999).all()
    pd.testing.assert_frame_equal(before, fitted.predict())


def test_known_future_lead_policy_and_past_features():
    """Allows a disabled lead while rejecting unannounced active inputs."""
    train, fresh = _split()
    both = pd.concat([train, fresh])
    both["offer"] = both.ds.dt.day_of_week
    both["known_at"] = both.ds - 5 * _DAY
    both["signal"] = both.y / 2
    train = both[both.ds < fresh.ds.min()]
    fresh = both[
        (both.ds >= fresh.ds.min()) & (both.ds < fresh.ds.min() + 4 * _DAY)
    ].copy()
    model = forecast.Predictor(
        3, known=["offer"], known_by_horizon={2: []}, past=["signal"]
    ).fit(
        train,
        models={"linear": forecast.regression(strategy="direct")},
        windows=1,
    )
    baseline = replay_predictor(model, fresh)
    fresh.loc[fresh.ds == model.origin + 2 * _DAY, ["offer", "known_at"]] = [
        np.nan,
        pd.NaT,
    ]
    fresh.loc[fresh.ds > model.origin, "signal"] = 10_000
    pd.testing.assert_frame_equal(baseline, replay_predictor(model, fresh))
    fresh.loc[fresh.ds == fresh.ds.max(), "known_at"] = model.origin + _DAY
    with pytest.raises(ValueError, match="known|released|published"):
        replay_predictor(model, fresh)


def test_weighted_scores_and_direction_sorting():
    """Computes a penalized loss by hand after excluding one forecast lead."""
    train, fresh = _split()
    model = forecast.Predictor(
        3, metric="mae", direction_penalty=2, horizon_weight=[1, 0, 4]
    ).fit(train, windows=1)
    rows = replay_predictor(model, fresh, step=2)
    report = predictor_leaderboard(
        model, fresh, sort_by="direction_accuracy", step=2
    )
    assert report.test_direction_accuracy.is_monotonic_decreasing
    assert predictor_leaderboard(
        model, sort_by="mae"
    ).validation_mae.is_monotonic_increasing
    for name, result in report.set_index("model").iterrows():
        block = rows[rows.model == name]
        weights = block.horizon.map({1: 1, 2: 0, 3: 4})
        miss = np.sign(block.prediction - block.reference) != np.sign(
            block.actual - block.reference
        )
        errors = (block.prediction - block.actual).abs()
        assert result.test_n == (weights > 0).sum()
        assert result.test_loss == pytest.approx(
            np.average(errors + 2 * miss, weights=weights)
        )


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"windows": 0}, "windows"),
        ({"step": -1}, "step"),
        ({"windows": 3}, "Not enough"),
        ({"cutoffs": [], "step": 1}, "without"),
        ({"cutoffs": ["2025-03-01"] * 2}, "distinct"),
        ({"cutoffs": ["2025-02-20"]}, "complete"),
        ({"cutoffs": ["2025-03-03"]}, "complete"),
        ({"models": []}, "nonempty"),
        ({"models": ["missing"]}, "models"),
        ({"models": ["ridge", "ridge"]}, "distinct"),
        ({"extra_info": "yes"}, "boolean"),
        ({"sort_by": "unknown"}, "sort_by"),
    ],
)
def test_invalid_selection(fitted, options, reason):
    _, fresh = _split()
    with pytest.raises(ValueError, match=reason):
        predictor_leaderboard(fitted, fresh, **options)


def test_incomplete_panels_and_cutoffs(fitted):
    _, fresh = _split()
    partial = pd.DataFrame({"unique_id": ["001"], "origin": [fitted.origin]})
    with pytest.raises(ValueError, match="shared"):
        replay_predictor(fitted, fresh, cutoffs=partial)
    with pytest.raises(ValueError, match="fresh"):
        predictor_leaderboard(fitted, windows=1)
    with pytest.raises(ValueError, match="enough"):
        replay_predictor(fitted, fresh[fresh.ds == fitted.origin])
    with pytest.raises(ValueError, match="observed"):
        replay_predictor(fitted, fresh.assign(y=np.nan))
    with pytest.raises(ValueError, match="precedes"):
        replay_predictor(fitted, fresh.assign(available_at=fresh.ds - _DAY))
    for bad in (fresh.iloc[1:], fresh.assign(unique_id="NA")):
        with pytest.raises(ValueError, match="every fitted"):
            replay_predictor(fitted, bad)


def test_single_member_and_hourly_continuation_in_another_time_zone():
    """Matches one member on a series crossing a daylight saving change."""
    history = pd.DataFrame(
        {
            "ds": pd.date_range(
                "2025-03-07", periods=56, freq="h", tz="America/New_York"
            ),
            "y": np.cos(np.arange(56) / 3),
        }
    )
    model = forecast.Predictor(2, freq="h").fit(
        history.iloc[:49], models={"linear": forecast.regression()}, windows=1
    )
    observed = history.iloc[49:].copy()
    observed["ds"] = observed.ds.dt.tz_convert("Europe/Rome")
    forecast_rows = replay_predictor(
        model, observed, models="linear", cutoffs=[model.origin]
    )
    assert forecast_rows.model.tolist() == ["linear", "linear"]
    np.testing.assert_allclose(
        forecast_rows.prediction, model.predict(model="linear").prediction
    )
    pd.testing.assert_series_equal(
        forecast_rows.available_at,
        forecast_rows.ds + pd.Timedelta(1, "h") - pd.Timedelta(1, "ns"),
        check_names=False,
    )
    report = predictor_leaderboard(model, observed, models=["linear"])
    assert report.model.tolist() == ["linear"]
    assert report.test_n.tolist() == [6]


def test_a_model_fitted_alone_is_scored_on_fresh_data():
    """After fit_single there are fresh scores but no validation scores."""
    train, fresh = _split()
    model = forecast.Predictor(3, metric="mae").fit_single(
        train, forecast.regression(), name="ridge"
    )
    horizon = fresh[fresh.ds < fresh.ds.min() + 3 * _DAY]
    board = predictor_leaderboard(
        model, horizon, sort_by="mae", extra_info=True
    )
    expected = model.evaluate(horizon).set_index("model").mae
    pd.testing.assert_series_equal(
        board.set_index("model").test_mae, expected, check_names=False
    )
    assert board.refit_seconds[board.model == "ridge"].item() > 0
    assert predictor_leaderboard(model).to_dict("list") == {
        "model": ["ridge", "ensemble"]
    }
    with pytest.raises(ValueError, match="'mae'.*fit_single.*Pass data"):
        predictor_leaderboard(model, sort_by="mae")


def _slow(history, future, *, freq):
    """Repeats the last value after a short wait, like a model that fits."""
    del freq
    time.sleep(0.2)
    last = history.groupby("unique_id")["y"].last()
    return future.assign(prediction=future["unique_id"].map(last))


def test_leaderboard_shows_the_time_of_each_forecast():
    """Local models work at predict, which the time of the refit hides."""
    train, fresh = _split()
    model = forecast.Predictor(3, metric="mae").fit(
        train, {"slow": _slow, "ridge": forecast.regression()}, windows=2
    )
    board = predictor_leaderboard(model, fresh, windows=2, extra_info=True)
    seconds = board.set_index("model").test_seconds
    assert board.set_index("model").refit_seconds["slow"] < 0.2
    # The wait comes back in each of the two windows.
    assert seconds["slow"] >= 0.4
    assert 0 < seconds["ridge"] < seconds["slow"]
    used = [name for name, weight in model.weights.items() if weight]
    assert seconds["ensemble"] == pytest.approx(seconds[used].sum())
    assert "test_seconds" not in predictor_leaderboard(model, fresh)
    assert "test_seconds" not in predictor_leaderboard(model, extra_info=True)


def test_the_ensemble_counts_members_that_are_not_shown():
    """A report on the ensemble alone still has the time of its members."""
    train, fresh = _split()
    model = forecast.Predictor(3, metric="mae").fit_single(
        train, _slow, name="slow"
    )
    board = predictor_leaderboard(
        model, fresh, models="ensemble", windows=1, extra_info=True
    )
    assert board.model.tolist() == ["ensemble"]
    assert board.test_seconds.item() >= 0.2
