# SPDX-License-Identifier: SUL-1.0
"""Inputs measured against the usual level of their own series."""

import dataclasses
import functools
import json

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import ensemble

from falak_ml import forecast
from falak_ml.forecast import _distributed_fit
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import persistence_schema

_LAGS = {"lags": (1, 2, 7), "windows": (7,)}


def _panel(series=4, days=140, levels=4.0, seed=3):
    """Simulates demand that follows each series' own temperature."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days)
    parts = []
    for index in range(series):
        temp = 20 + levels * index + rng.normal(scale=3, size=days).cumsum() / 9
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": f"meter-{index}",
                    "ds": dates,
                    "temp": temp,
                    "wind": rng.gamma(2, 1 + index, size=days),
                    "y": 50 + 10 * index + 3 * temp + rng.normal(size=days),
                    "known_at": dates - pd.Timedelta(30, "D"),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _split(frame, days=7):
    cut = np.sort(frame["ds"].unique())[-days]
    return frame[frame["ds"] < cut], frame[frame["ds"] >= cut]


def _by_hand(train, frame, name):
    """Calculates the expected copy without using the library."""
    levels = train.groupby("unique_id")[name]
    ids = frame["unique_id"]
    copy = (frame[name] - ids.map(levels.mean())) / ids.map(levels.std(ddof=0))
    seen = copy[train.index]
    return copy.clip(1.5 * seen.min(), 1.5 * seen.max())


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_matches_a_column_scaled_by_hand(strategy):
    frame = _panel()
    train, test = _split(frame)
    recipe = forecast.regression(
        strategy=strategy, scale_inputs=["temp"], **_LAGS
    )
    fitted = forecast.fit_regression(train, recipe, horizon=7, known=["temp"])
    frame["copy"] = _by_hand(train, frame, "temp")
    manual_train, manual_test = _split(frame)
    manual = forecast.fit_regression(
        manual_train,
        forecast.regression(strategy=strategy, **_LAGS),
        horizon=7,
        known=["temp", "copy"],
    )
    pd.testing.assert_frame_equal(
        fitted.predict(future=test.drop(columns="y")),
        manual.predict(future=manual_test.drop(columns="y")),
    )
    assert "known_temp_vs_usual" in fitted.feature_names


def test_past_inputs_follow_updates():
    frame = _panel()
    train, test = _split(frame)
    recipe = forecast.regression(
        strategy="direct", scale_inputs=["wind"], **_LAGS
    )
    fitted = forecast.fit_regression(train, recipe, horizon=3, past=["wind"])
    frame["copy"] = _by_hand(train, frame, "wind")
    manual_train, manual_test = _split(frame)
    manual = forecast.fit_regression(
        manual_train,
        forecast.regression(strategy="direct", **_LAGS),
        horizon=3,
        past=["wind", "copy"],
    )
    fitted.update(test)
    manual.update(manual_test)
    pd.testing.assert_frame_equal(fitted.predict(), manual.predict())


def test_different_levels_no_longer_hide_the_input():
    frame = _panel(series=5)
    errors = {}
    for choice in (False, None):
        recipe = forecast.regression(scale_inputs=choice, **_LAGS)
        fitted = forecast.Predictor(7, known=["temp"], metric="mae").fit(
            frame, {"ridge": recipe}, windows=3
        )
        errors[choice] = fitted.leaderboard()["mae"].min()
    # Unit noise alone leaves a mean absolute error of about 0.8.
    assert errors[None] < 1.1
    assert errors[None] < 0.6 * errors[False]


def test_backtest_uses_levels_known_at_each_origin():
    frame = _panel()
    recipe = forecast.regression(scale_inputs=["temp"], **_LAGS)
    options = {"horizon": 7, "known": ["temp"]}
    rows = forecast.backtest_staggered(frame, recipe, windows=3, **options)
    for origin, issued in rows.groupby("origin"):
        train = frame[frame["ds"] < origin]
        ends = origin + pd.Timedelta(7, "D")
        future = frame[frame["ds"].between(origin, ends, inclusive="left")]
        fitted = forecast.fit_regression(train, recipe, **options)
        expected = fitted.predict(future=future.drop(columns="y"))
        np.testing.assert_allclose(
            issued["prediction"], expected["prediction"], rtol=1e-12
        )


def _expected(frame, recipe, origin, known=("temp",), **options):
    """Fits on earlier rows alone and forecasts one week."""
    ends = origin + pd.Timedelta(7, "D")
    future = frame[frame["ds"].between(origin, ends, inclusive="left")]
    fitted = forecast.fit_regression(
        frame[frame["ds"] < origin], recipe, horizon=7, known=known, **options
    )
    assert any("vs_usual" in name for name in fitted.feature_names)
    result = fitted.predict(
        future=future[["unique_id", "ds", "known_at", *known]]
    )
    return result["prediction"].to_numpy()


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_plain_runs_use_levels_known_at_each_origin(strategy):
    frame = _panel()
    recipe = forecast.regression(
        strategy=strategy, scale_inputs=["temp"], **_LAGS
    )
    past, future = _split(frame)
    result = forecast.run(
        pd.concat([past, future.assign(y=np.nan)]),
        {"ridge": recipe},
        horizon=7,
        windows=2,
        known=["temp"],
        ensemble=False,
        select=False,
    )
    for origin, issued in result.backtest.groupby("origin"):
        np.testing.assert_allclose(
            issued.sort_values(["unique_id", "ds"])["prediction"],
            _expected(past, recipe, origin),
            rtol=1e-9,
        )
    np.testing.assert_allclose(
        result.future.sort_values(["unique_id", "ds"])["prediction"],
        _expected(frame, recipe, future["ds"].min()),
        rtol=1e-9,
    )


def test_rolling_fits_use_the_levels_of_their_last_refit():
    frame = _panel()
    recipe = forecast.regression(
        strategy="direct", scale_inputs=["temp", "wind"], **_LAGS
    )
    result = forecast.regression_backtest(
        frame,
        {"ridge": recipe},
        horizon=7,
        windows=2,
        known=["temp"],
        past=["wind"],
        level=None,
        refit=False,
    )
    first, last = np.sort(result.predictions["origin"].unique())
    issued = result.predictions.query("origin == @first")
    np.testing.assert_allclose(
        issued.sort_values(["unique_id", "ds"])["prediction"],
        _expected(frame, recipe, first, past=["wind"]),
        rtol=1e-9,
    )
    # The second forecast reuses that fit after one week of new values.
    fitted = forecast.fit_regression(
        frame[frame["ds"] < first],
        recipe,
        horizon=7,
        known=["temp"],
        past=["wind"],
    )
    week = frame["ds"].between(first, last, inclusive="left")
    fitted.update(frame[week])
    later = frame.loc[frame["ds"] >= last].drop(columns=["y", "wind"])
    issued = result.predictions.query("origin == @last")
    np.testing.assert_allclose(
        issued.sort_values(["unique_id", "ds"])["prediction"],
        fitted.predict(future=later)["prediction"],
        rtol=1e-9,
    )


def test_delayed_forecasts_scale_released_rows_only(tmp_path):
    frame = _panel(days=100)
    frame["available_at"] = frame["ds"] + pd.Timedelta(20, "h")
    cut = pd.Timestamp("2025-04-05")
    # The last two reports of one meter arrive late.
    late = (frame["unique_id"] == "meter-2") & (
        frame["ds"] >= cut - pd.Timedelta(2, "D")
    )
    frame.loc[late, "available_at"] += pd.Timedelta(30, "D")
    recipe = forecast.regression(
        strategy="direct", scale_inputs=["temp"], **_LAGS
    )
    fitted = forecast.fit_delayed(
        frame[frame["ds"] < cut], recipe, origin=cut, horizon=2, known=["temp"]
    )
    keys = fitted.make_future_dataframe()
    inputs = keys.merge(frame[["unique_id", "ds", "temp", "known_at"]])
    issued = fitted.predict(future=inputs)
    path = tmp_path / "delayed"
    fitted.save(path, data_only=True)
    loaded = forecast.DelayedPredictor.load(path)
    pd.testing.assert_frame_equal(loaded.predict(future=inputs), issued)
    by_hand = forecast.backtest_staggered(
        frame[frame["ds"] < cut + pd.Timedelta(2, "D")].assign(
            available_at=lambda rows: rows["available_at"].clip(
                lower=rows["ds"]
            )
        ),
        recipe,
        horizon=2,
        cutoffs=[cut],
        known=["temp"],
    )
    np.testing.assert_allclose(
        issued["prediction"], by_hand["prediction"], rtol=1e-9
    )
    plain = forecast.fit_delayed(
        frame[frame["ds"] < cut],
        dataclasses.replace(recipe, scale_inputs=False),
        origin=cut,
        horizon=2,
        known=["temp"],
    )
    gap = plain.predict(future=inputs)["prediction"] - issued["prediction"]
    assert gap.abs().max() > 0.01


def test_quantile_models_scale_their_inputs():
    frame = _panel()
    past, future = _split(frame)
    data = pd.concat([past, future.assign(y=np.nan)])
    losses = {}
    for choice in (False, True):
        model = forecast.quantile_regression(
            strategy="direct", scale_inputs=choice, **_LAGS
        )
        rows = forecast.probabilistic(
            data, {"trees": model}, horizon=2, known=["temp"]
        )
        losses[choice] = rows["prediction"].to_numpy()
    assert not np.allclose(losses[False], losses[True])


def test_weighted_quantile_models_scale_future_inputs():
    past, future = _split(_panel(), days=2)
    data = pd.concat([past, future.assign(y=np.nan)])
    trees = ensemble.GradientBoostingRegressor(
        loss="quantile", alpha=0.5, n_estimators=9, random_state=0
    )
    model = forecast.quantile_regression(
        (0.5,),
        estimator_factory=lambda level: base.clone(trees),
        strategy="direct",
        scale_inputs=["temp"],
        **_LAGS,
    )
    # The median model equals a point model with the same loss.
    point = forecast.fit_regression(
        past.assign(weight=1.0),
        forecast.regression(
            trees,
            strategy="direct",
            scale_inputs=["temp"],
            **_LAGS,
        ),
        horizon=2,
        known=["temp"],
        sample_weight="weight",
    ).predict(future=future.drop(columns="y"))
    fitted = forecast.Predictor(
        2, known=["temp"], sample_weight="weight"
    ).fit_quantiles(
        data.assign(weight=1.0),
        {"trees": model},
        quantiles=(0.5,),
        windows=2,
        ensemble=False,
    )
    np.testing.assert_allclose(fitted.future["prediction"], point["prediction"])


@pytest.mark.parametrize(
    "build",
    [
        functools.partial(forecast.quantile_regression, strategy="recursive"),
        functools.partial(forecast.forest_quantiles, strategy="direct"),
    ],
    ids=["recursive", "forest"],
)
def test_weighted_distributions_scale_future_inputs(build):
    frame = _panel().assign(weight=1.0)
    past, _ = _split(frame, days=2)
    frame["copy"] = _by_hand(past, frame, "temp")
    frame.loc[frame.index.difference(past.index), "y"] = np.nan

    def issue(known, **options):
        predictor = forecast.Predictor(2, known=known, sample_weight="weight")
        fitted = predictor.fit_quantiles(
            frame,
            {"trees": build((0.2, 0.8), **options, **_LAGS)},
            quantiles=(0.2, 0.8),
            windows=1,
            ensemble=False,
        )
        return fitted.future["prediction"]

    scaled = issue(["temp"], scale_inputs=["temp"])
    np.testing.assert_allclose(scaled, issue(["temp", "copy"]))
    assert not np.allclose(scaled, issue(["temp"]))


def test_picks_only_inputs_with_a_level_per_series():
    frame = _panel()
    dates = frame["ds"]
    frame["promo"] = (np.arange(len(frame)) % 9 == 0).astype(float)
    frame["shared"] = np.sin(dates.dt.day_of_year.to_numpy() / 5)
    frame["size"] = frame["unique_id"].str[-1].astype(float)
    known = ["temp", "promo", "shared", "size"]
    recipe = forecast.regression(scale_inputs=True, **_LAGS)
    fitted = forecast.fit_regression(frame, recipe, known=known)
    copies = [name for name in fitted.feature_names if "vs_usual" in name]
    assert copies == ["known_temp_vs_usual"]


def test_one_series_keeps_its_original_design():
    frame = _panel(series=1)
    fits = [
        forecast.fit_regression(
            frame,
            forecast.regression(scale_inputs=choice, **_LAGS),
            known=["temp"],
        )
        for choice in (True, False)
    ]
    assert fits[0].feature_names == fits[1].feature_names


def test_sudden_jumps_stop_near_the_training_extremes():
    frame = _panel()
    train, test = _split(frame)
    recipe = forecast.regression(scale_inputs=["temp"], **_LAGS)
    fitted = forecast.fit_regression(train, recipe, known=["temp"])
    first = test.groupby("unique_id").head(1).drop(columns="y")
    copies = []

    def keep(rows):
        copies.append(rows["known_temp_vs_usual"].to_numpy())
        return rows

    for temp in (1e3, 1e6):
        fitted.predict(future=first.assign(temp=temp), before_predict=keep)
    highest = 1.5 * _by_hand(train, train, "temp").max()
    np.testing.assert_allclose(copies, highest)


def test_levels_of_new_and_constant_series():
    frame = _panel()
    train, test = _split(frame)
    steady = train["unique_id"] == "meter-0"
    train = train.assign(temp=train["temp"].mask(steady, 20.0))
    known = train["unique_id"] != "meter-3"
    recipe = forecast.regression(scale_inputs=["temp"], **_LAGS)
    fitted = forecast.fit_regression(train[known], recipe, known=["temp"])
    # pylint: disable=protected-access
    scales = fitted._schema.scales
    center, spread = scales.rows(["meter-0", "meter-1", "meter-2"])
    np.testing.assert_allclose(center[0], 20.0)
    np.testing.assert_allclose(spread[0], np.median(spread[1:]))
    moved = fitted.transfer(train[~known])
    new = train.loc[~known, "temp"]
    center, spread = moved._schema.scales.rows(["meter-3"])
    np.testing.assert_allclose(center, [[new.mean()]])
    np.testing.assert_allclose(spread, [[new.std(ddof=0)]])
    future = test[test["unique_id"] == "meter-3"].drop(columns="y")
    first = future.head(1)
    assert np.isfinite(moved.predict(1, future=first)["prediction"]).all()


def test_saved_models_keep_their_levels(tmp_path):
    frame = _panel()
    train, test = _split(frame)
    recipe = forecast.regression(
        strategy="stacked", scale_inputs=["temp", "wind"], **_LAGS
    )
    fitted = forecast.fit_regression(
        train, recipe, horizon=7, known=["temp"], past=["wind"]
    ).subset(["meter-1", "meter-3"])
    test = test[test["unique_id"].isin(["meter-1", "meter-3"])]
    path = tmp_path / "model.falak"
    forecast.save_regression(fitted, path, data_only=True)
    loaded = forecast.load_regression(path)
    future = test.drop(columns="y")
    pd.testing.assert_frame_equal(
        loaded.predict(future=future), fitted.predict(future=future)
    )
    pd.testing.assert_frame_equal(
        loaded.update(test).predict(future=_later(future)),
        fitted.update(test).predict(future=_later(future)),
    )


def _later(future):
    return future.assign(ds=future["ds"] + pd.Timedelta(7, "D"))


def test_archives_reject_impossible_levels():
    frame = _panel()
    recipe = forecast.regression(scale_inputs=["temp"], **_LAGS)
    fitted = forecast.fit_regression(frame, recipe, known=["temp"])
    info = json.loads(json.dumps(persistence_schema.describe(fitted)))
    assert info["schema"]["known"] == ["temp"]
    layout = persistence_schema.parse(info)
    assert layout.shapes()["input_center"] == (4, 1)
    for wrong in (["wind"], ["temp", "temp"], "temp"):
        with pytest.raises(ValueError):
            persistence_schema.parse(dict(info, scaled_inputs=wrong))


def test_original_archives_do_not_change():
    fitted = forecast.fit_regression(_panel(), known=["temp"])
    info = persistence_schema.describe(fitted)
    assert "scaled_inputs" not in info
    assert "scale_inputs" not in info["model"]


def test_predictor_leaves_positional_estimators_alone():
    trees = ensemble.HistGradientBoostingRegressor(max_iter=5)
    limited = ensemble.HistGradientBoostingRegressor(
        max_iter=5, monotonic_cst=[0] * 5 + [1] + [0] * 7
    )
    recipes = {
        "free": forecast.regression(trees, **_LAGS),
        "limited": forecast.regression(limited, **_LAGS),
        "raw": forecast.regression(trees, scale=False, **_LAGS),
        "refused": forecast.regression(trees, scale_inputs=False, **_LAGS),
    }
    chosen = {
        name: input_scales.enable(recipe).scale_inputs
        for name, recipe in recipes.items()
    }
    assert chosen == {
        "free": True,
        "limited": None,
        "raw": None,
        "refused": False,
    }


def test_predictor_survives_saving_updates_and_new_series(tmp_path):
    frame = _panel(series=5)
    current = frame["unique_id"] != "meter-4"
    train, test = _split(frame[current], 14)
    first, second = test[
        test["ds"] < test["ds"].min() + pd.Timedelta(7, "D")
    ], (test[test["ds"] >= test["ds"].min() + pd.Timedelta(7, "D")])
    predictor = forecast.Predictor(7, known=["temp"], past=["wind"])
    predictor.fit(train, windows=2)
    names = predictor.get_model("ridge").feature_names
    assert {"known_temp_vs_usual", "past_wind_vs_usual"} < set(names)
    predictor.save(tmp_path / "model.falak", data_only=True)
    loaded = forecast.Predictor.load(tmp_path / "model.falak")
    for state in (predictor, loaded):
        state.update(first)
    future = second.drop(columns="y")
    pd.testing.assert_frame_equal(
        predictor.predict(future), loaded.predict(future)
    )
    panel = predictor.evaluate_panel(frame[~current], windows=1)
    assert panel["mae"].notna().all()
    shares = predictor.feature_importance(second, features=["temp", "wind"])
    assert shares.set_index("feature")["importance"]["temp"] > 0


def test_importance_moves_both_copies_of_a_past_input():
    frame = _panel()
    recipe = forecast.regression(
        strategy="stacked", scale_inputs=["wind"], **_LAGS
    )
    fitted = forecast.fit_regression(frame, recipe, past=["wind"])
    # pylint: disable=protected-access
    fields = fitted._schema
    values = np.arange(4.0)
    copies = fields.scales.copy("wind", fitted._ids, values)
    center, spread = fields.scales.rows(fitted._ids)
    np.testing.assert_allclose(copies * spread[:, 0] + center[:, 0], values)


def test_each_lead_sees_both_copies_or_neither():
    frame = _panel()
    train, test = _split(frame, 2)
    recipe = forecast.regression(
        strategy="direct", scale_inputs=["temp"], **_LAGS
    )
    fitted = forecast.fit_regression(
        train,
        recipe,
        horizon=2,
        known=["temp"],
        known_by_horizon={2: []},
    )
    future = test.drop(columns="y")
    changed = future.assign(temp=future["temp"] + 5)
    before, after = (
        fitted.predict(future=rows).set_index("horizon")["prediction"]
        for rows in (future, changed)
    )
    assert (before.loc[1] != after.loc[1]).all()
    assert (before.loc[2] == after.loc[2]).all()


def test_ended_series_train_with_their_own_levels():
    frame = _panel()
    ended = (frame["unique_id"] == "meter-2") & (
        frame["ds"] >= frame["ds"].max() - pd.Timedelta(20, "D")
    )
    predictor = forecast.Predictor(3, known=["temp"], keep_ended=True)
    predictor.fit(
        frame[~ended],
        {"ridge": forecast.regression(**_LAGS)},
        windows=2,
    )
    member = predictor.get_model("ridge")
    assert "known_temp_vs_usual" in member.feature_names
    assert "meter-2" not in set(member.make_future_dataframe()["unique_id"])


def test_requests_that_cannot_be_met():
    frame = _panel()
    with pytest.raises(ValueError, match="known or past columns"):
        forecast.fit_regression(
            frame,
            forecast.regression(scale_inputs=["wind"], **_LAGS),
            known=["temp"],
        )
    for wrong in ("temp", ["temp", "temp"], [1]):
        with pytest.raises((TypeError, ValueError)):
            forecast.regression(scale_inputs=wrong)
    recipe = forecast.regression(scale_inputs=True, **_LAGS)
    with pytest.raises(ValueError, match="does not support scale_inputs"):
        _distributed_fit._history(  # pylint: disable=protected-access
            frame, forecast.Predictor(2), recipe, None, None, None, 1
        )
