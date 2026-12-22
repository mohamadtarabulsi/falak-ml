# SPDX-License-Identifier: SUL-1.0
"""Predictors that keep short series out of training and still forecast them."""

import functools
import re

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(name, count, level=10.0):
    """Builds a weekly cycle ending on the shared final date."""
    dates = pd.date_range(end="2024-03-31", periods=count)
    noise = np.random.default_rng(count).normal(scale=0.1, size=count)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": dates,
            "y": level + dates.day_of_week.to_numpy() + noise,
            "price": 1.0 + dates.day_of_week.to_numpy() % 2,
            "known_at": pd.Timestamp("2023-01-01"),
            "store": "new" if name == "tiny" else "old",
        }
    )


def _panel():
    """Combines two long series with a week and three days of history."""
    return pd.concat(
        [
            _series("long", 90),
            _series("other", 80, 20.0),
            _series("tiny", 3, 40.0),
            _series("week", 12, 30.0),
        ],
        ignore_index=True,
    )


def _predictor(**options):
    return forecast.Predictor(3, min_history=20, **options)


def _outcomes(predictor):
    """Fills the next horizon with a constant."""
    return predictor.make_future_dataframe().assign(
        y=12.0, price=1.0, known_at=pd.Timestamp("2023-01-01"), store="old"
    )


def test_long_series_are_unaffected():
    data = _panel()
    predictor = _predictor().fit(data, preset="fast", windows=2)
    alone = forecast.Predictor(3).fit(
        data[data["unique_id"].isin(["long", "other"])],
        preset="fast",
        windows=2,
    )
    issued = predictor.predict()
    assert issued["unique_id"].unique().tolist() == [
        "long",
        "other",
        "tiny",
        "week",
    ]
    pd.testing.assert_frame_equal(issued.iloc[:6], alone.predict())
    pd.testing.assert_frame_equal(predictor.leaderboard(), alone.leaderboard())
    methods = predictor.short_series.set_index(["unique_id", "model"])
    assert methods.loc[("week", "ridge"), "method"] == "fitted"
    assert methods.loc[("tiny", "ridge"), "method"] == "baseline"
    assert methods.loc[("tiny", "naive"), "rows"] == 3
    assert alone.short_series.empty
    grid = predictor.make_future_dataframe()
    pd.testing.assert_frame_equal(issued[["unique_id", "ds"]], grid)


def test_baseline_repeats_a_complete_cycle():
    data = _panel()
    recipe = forecast.regression(lags=(1, 14))
    predictor = _predictor().fit_single(data, recipe)
    issued = predictor.predict().set_index("unique_id")["prediction"]
    week = data.loc[data["unique_id"] == "week", "y"].to_numpy()
    tiny = data.loc[data["unique_id"] == "tiny", "y"].to_numpy()
    assert issued["week"].tolist() == week[-7:-4].tolist()
    assert issued["tiny"].tolist() == [tiny[-1]] * 3


def test_update_archive_and_retraining(tmp_path):
    predictor = _predictor().fit(
        _panel(), preset="fast", windows=2, calibration_windows=5
    )
    intervals = predictor.predict_intervals()
    assert (intervals["upper"] > intervals["lower"]).all()
    with pytest.raises(ValueError, match="Pool by horizon"):
        predictor.predict_intervals(by=("unique_id",))
    path = tmp_path / "short.falak"
    predictor.save(path, data_only=True)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())
    with forecast.PredictorStore(path) as store:
        pd.testing.assert_frame_equal(store.predict(), predictor.predict())
        grid = store.make_future_dataframe()
    pd.testing.assert_frame_equal(grid, predictor.make_future_dataframe())

    assert loaded.evaluate(_outcomes(loaded))["n"].eq(12).all()
    loaded.update(_outcomes(loaded))
    assert loaded.short_series["rows"].unique().tolist() == [6, 15]
    for _ in range(2):
        loaded.update(_outcomes(loaded), refit=True)
    assert loaded.short_series["unique_id"].unique().tolist() == ["tiny"]
    loaded.save(path, data_only=True)
    again = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(again.predict(), loaded.predict())
    for _ in range(3):
        again.update(_outcomes(again), refit=True)
    assert again.short_series.empty
    again.save(path, data_only=True)
    assert forecast.Predictor.load(path).short_series.empty


def test_known_inputs_and_unseen_labels():
    data = _panel()
    predictor = _predictor(known=["price"], categorical=["store"])
    predictor.fit(data, preset="fast", windows=2)
    methods = predictor.short_series.set_index(["unique_id", "model"])
    assert methods.loc[("week", "ridge"), "method"] == "fitted"
    future = _outcomes(predictor).drop(columns=["y", "store"])
    assert len(predictor.predict(future)) == 12
    with pytest.raises(ValueError, match="one row per future ID"):
        predictor.predict(future.iloc[:-1])
    importance = predictor.feature_importance(
        _outcomes(predictor).drop(columns="store"), repeats=2
    )
    assert importance["n_series"].eq(2).all()
    longer = pd.concat([data, _series("tiny", 30)]).drop_duplicates(
        ["unique_id", "ds"], keep="last"
    )
    longer = longer[~longer["unique_id"].isin(["week"])]
    moved = _predictor(known=["price"], categorical=["store"])
    moved.fit(data[data["unique_id"] != "tiny"], preset="fast", windows=2)
    issued = moved.predict_panel(
        longer.sort_values(["unique_id", "ds"]),
        future[future["unique_id"] != "week"],
        models="ridge",
    )
    tiny = issued.loc[issued["unique_id"] == "tiny", "prediction"]
    values = longer.loc[longer["unique_id"] == "tiny", "y"].to_numpy()
    assert tiny.tolist() == values[-7:-4].tolist()


def test_panel_transfer_and_tuning_data():
    data = _panel()
    predictor = _predictor().fit(data, preset="fast", windows=2)
    pd.testing.assert_frame_equal(
        predictor.predict_panel(data, models="ensemble"), predictor.predict()
    )
    new = pd.concat([_series("new", 40), _series("tiny2", 2)])
    alone = predictor.predict_panel(_series("tiny2", 2), models="ensemble")
    moved = predictor.transfer(new)
    assert moved.short_series["unique_id"].unique().tolist() == ["tiny2"]
    issued = moved.predict()
    pd.testing.assert_frame_equal(
        issued[issued["unique_id"] == "tiny2"].reset_index(drop=True), alone
    )
    rows = predictor.panel_predictions(
        pd.concat([_series("fresh", 12)]).assign(
            ds=lambda frame: frame["ds"] + pd.Timedelta(12, "D")
        ),
        windows=2,
    )
    assert rows.groupby("model").size().eq(6).all()

    dates = pd.date_range("2024-04-01", periods=6)
    actuals = pd.concat(
        [
            pd.DataFrame({"unique_id": name, "ds": dates, "y": 12.0})
            for name in data["unique_id"].unique()
        ]
    )
    replayed = forecast.replay_predictor(predictor, actuals, windows=2)
    assert replayed.groupby("model").size().eq(24).all()

    cut = pd.Timestamp("2024-03-29")
    early, late = data[data["ds"] < cut], data[data["ds"] >= cut]
    early = early[early["unique_id"] != "tiny"]
    late = late[late["unique_id"] != "tiny"]
    tuned = _predictor().fit(early, preset="fast", tuning_data=late)
    assert tuned.short_series["rows"].unique().tolist() == [12]
    assert tuned.origin == pd.Timestamp("2024-04-01")
    with pytest.raises(ValueError, match="same IDs"):
        _predictor().fit(early, preset="fast", tuning_data=data[-5:])


def test_errors_name_the_option():
    data = _panel()
    with pytest.raises(ValueError, match="min_history=7"):
        forecast.Predictor(3).fit(data, preset="fast", windows=2)
    with pytest.raises(ValueError, match="No series has min_history=95"):
        forecast.Predictor(3, min_history=95).fit(data)
    with pytest.raises(ValueError, match="min_history"):
        forecast.Predictor(3, min_history=-1)
    predictor = _predictor().fit(data, preset="fast", windows=2)
    for call in (
        lambda: forecast.LivePredictor(predictor),
        lambda: forecast.StaggeredPredictor(predictor),
        lambda: forecast.adapt_predictor(
            predictor, _series("n", 40), windows=2
        ),
    ):
        with pytest.raises(ValueError, match="without min_history"):
            call()


def test_gaps_and_integer_steps():
    data = _panel().drop([40, 180])
    predictor = _predictor(max_gap=1).fit(data, preset="fast", windows=2)
    assert predictor.filled["unique_id"].tolist() == ["long", "week"]
    steps = _panel()[["unique_id", "ds", "y"]]
    steps["ds"] = (steps["ds"] - pd.Timestamp("2024-01-01")).dt.days
    numbered = forecast.Predictor(3, freq=1, min_history=20)
    numbered.fit(steps, preset="fast", windows=2)
    assert numbered.predict()["ds"].tolist() == [91, 92, 93] * 4


def _advice(text):
    """Reads each alternative of an error as predictor and fit options."""
    for choice in re.search("Use (.*)", text)[1].split(", or "):
        found = dict(re.findall(r"(windows|min_history)=(\d+)", choice))
        least = int(found.pop("min_history", 0))
        yield least, {name: int(value) for name, value in found.items()}


@pytest.mark.parametrize(
    "sizes, options, message",
    [
        ((14, 40), {}, "needs 17, 4 of them for .* Use windows=2, or Pred"),
        ((14, 15), {}, "needs 17, 4 of them for .* Use windows=2$"),
        ((16, 40), {"delay": 1}, "needs 18, 5 of them .* Use windows=2, or"),
        ((14, 40), {"step": 5}, "needs 19, 4 of them .* Use windows=2, or"),
        ((4, 40), {"windows": 1}, "needs 9, 4 of them .* Use Predictor"),
        ((4, 40), {"windows": "auto"}, "needs 9, 4 of them .* Use Predictor"),
        ((4, 15), {}, "needs 17, 4 of them .* Use windows=2 and Predictor"),
        ((3, 7), {}, "needs 17, 4 of them .* Use a shorter horizon"),
    ],
)
def test_settings_named_for_short_histories_work(sizes, options, message):
    data = pd.concat([_series("new", sizes[0]), _series("old", sizes[1])])
    models = {"naive": forecast.model("naive")}
    options = {"models": models, "calibration_windows": 1} | options
    delay = pd.Timedelta(options.pop("delay", 0), "D")
    data["available_at"] = (data["ds"] + delay).clip(upper=data["ds"].max())
    with pytest.raises(
        ValueError, match=f"new has {sizes[0]} .*{message}"
    ) as e:
        forecast.Predictor(4).fit(data, **options)
    if "horizon" in message:
        return
    for least, changes in _advice(str(e.value)):
        predictor = forecast.Predictor(4, min_history=least)
        assert len(predictor.fit(data, **options | changes).predict()) == 8


def _launch(rows, count=40, late=False, action="candidates", **options):
    """Previews or fits a preset for a new product beside an older one."""
    data = pd.concat([_series("new", rows), _series("old", count)])
    if late:
        # The value before the first of three windows arrives a day later.
        day = pd.Timedelta(1, "D")
        moved = data["ds"] == data["ds"].max() - 12 * day
        data["available_at"] = data["ds"].mask(moved, data["ds"] + day)
    predictor = forecast.Predictor(4, min_history=options.pop("least", 0))
    return getattr(predictor, action)(data, **options)


@pytest.mark.parametrize("rows, windows", [(15, 2), (13, 1)])
def test_short_series_shortens_validation_and_keeps_the_models(rows, windows):
    launch = functools.partial(_launch, rows, action="fit", preset="balanced")
    launch.keywords["exclude"] = ["extra_trees", "hist_boosting"]
    message = rf"^new has {rows} rows.* 3 windows, so windows={windows} is used"
    with pytest.warns(UserWarning, match=message) as caught:
        usual = launch()
    assert len(caught) == 1 and caught[0].filename == __file__
    chosen = launch(windows=windows)
    assert {"auto_theta", "ridge"} <= {*usual.model_names}
    pd.testing.assert_frame_equal(usual.predict(), chosen.predict())
    for fit in (usual, chosen):
        assert fit.validation_predictions()["origin"].nunique() == windows


@pytest.mark.parametrize("preset, least", [("medium_quality", 17), (None, 14)])
def test_named_min_history_keeps_three_windows(preset, least):
    with pytest.warns(UserWarning, match=rf"min_history={least}\)"):
        _launch(13, preset=preset)
    predictor = _launch(13, action="fit", preset="fast", least=least)
    assert predictor.validation_predictions()["origin"].nunique() == 3
    predictor = _launch(least, action="fit", preset="fast")
    assert predictor.validation_predictions()["origin"].nunique() == 3


@pytest.mark.parametrize(
    "rows, options, names, advice",
    [
        (13, {"windows": 3}, "ets, .*ridge", "windows=1, or .*=17"),
        (15, {"windows": 3}, "ets, theta, direct_ridge", "windows=2, or .*=17"),
        (14, {"windows": 3, "late": True}, "ets, .*ridge", r".*1, .*=\.{3}\)"),
        (17, {"calibration_windows": 1, "windows": 3}, "ets", ".*1, .*=21"),
        (13, {"cutoffs": ["2024-03-20"]}, "ets, .*ridge", r"Predictor\(m"),
        (13, {"windows": (1, 2)}, "ets, .*ridge", r"Predictor\(m"),
        (13, {"windows": 3, "count": 13}, "ets, .*ridge", "windows=1$"),
    ],
)
def test_warns_about_models_left_out(rows, options, names, advice):
    options["preset"] = "medium_quality"
    match = f"^new has {rows} rows.* Left out: {names}.*. Use {advice}"
    with pytest.warns(UserWarning, match=match) as caught:
        candidates = _launch(rows, **options)
    assert len(caught) == 1
    listed = str(caught[0].message).split("Left out: ")[1].split(". Use")[0]
    longer = _launch(33, **options | {"count": 40})
    missing = {*longer} - {*candidates, "seasonal"}
    assert missing == set(listed.split(", "))


def test_previewed_models_can_be_fitted():
    launch = functools.partial(_launch, 13, preset="medium_quality")
    with pytest.warns(UserWarning, match="Left out: ets, .*. Use windows=1"):
        models = launch()
    predictor = _launch(13, action="fit", models=models)
    assert predictor.validation_predictions()["origin"].nunique() == 3
    assert {*predictor.model_names} == {*models, "ensemble"}
    assert {"ridge", "ets"} <= {*launch(windows=1)}


def test_excluded_models_do_not_shorten_validation():
    predictor = _launch(13, action="fit", preset="fast", exclude=["ridge"])
    assert predictor.validation_predictions()["origin"].nunique() == 3
