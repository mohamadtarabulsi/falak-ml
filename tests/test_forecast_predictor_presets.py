# SPDX-License-Identifier: SUL-1.0
"""Validate history-aware predictor presets at the earliest training cutoff."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")


def _history(length=30, key="a"):
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range("2025-01-01", periods=length),
            "y": np.arange(float(length)),
        }
    )


_FAST = {"naive", "seasonal", "ridge"}
_BALANCED = _FAST | {"auto_theta", "extra_trees", "hist_boosting"}


@pytest.mark.parametrize(
    ("preset", "choices"),
    [
        ("fast", _FAST),
        ("balanced", _BALANCED),
        (
            "comprehensive",
            _BALANCED | {"direct_ridge", "boosting", "random_forest"},
        ),
        ("neural", _BALANCED | {"dlinear", "gru"}),
    ],
)
def test_presets_roundtrip(preset, choices, tmp_path):
    if preset == "neural":
        pytest.importorskip("torch")
    fit = forecast.Predictor(3).fit(_history(), preset=preset, windows=2)
    assert set(fit.model_names) == choices | {"ensemble"}
    path = tmp_path / "predictor"
    fit.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(fit.predict(), restored.predict())


def test_defaults_support_short_history():
    fit = forecast.Predictor(3).fit(_history(12), windows=2)
    assert set(fit.model_names) == {"ridge", "extra_trees", "naive", "ensemble"}
    assert len(fit.predict()) == 3
    left = "Left out: ridge, extra_trees. Use windows=1$"
    with pytest.warns(UserWarning, match=left):
        fit = forecast.Predictor(3).fit(_history(7), windows=2)
    assert set(fit.model_names) == {"naive", "ensemble"}
    assert len(fit.predict()) == 3


def _hours(length, seed=0):
    """Draws an hourly series with a daily cycle."""
    hours = np.arange(length)
    noise = np.random.default_rng(seed).normal(0, 0.5, length)
    dates = pd.date_range("2025-01-01", periods=length, freq="h")
    # The peak at 8 PM is as short as a single hour.
    peak = 10.0 * (hours % 24 == 20)
    return pd.DataFrame({"ds": dates, "y": 50 + peak + noise})


@pytest.mark.parametrize(
    ("length", "expected"),
    [(54, [*range(1, 8), 23]), (55, [*range(1, 8), 23, 24])],
)
def test_defaults_look_back_one_season_after_two_full_ones(length, expected):
    # Two windows of three hours leave 48 or 49 rows for the first model.
    data = _hours(length).assign(unique_id="a")
    lineup = forecast.Predictor(3, freq="h").candidates(data, windows=2)
    assert set(lineup) == _FAST | {"extra_trees"}
    for name in ("ridge", "extra_trees"):
        assert lineup[name].spec.lags == tuple(expected)
    future = data[["unique_id", "ds"]].tail(3)
    future["ds"] += pd.Timedelta(3, "h")
    repeated = lineup["seasonal"](data, future, freq="h")["prediction"]
    assert repeated.to_list() == data["y"].iloc[-24:-21].to_list()


def test_defaults_ignore_a_season_that_the_history_cannot_show():
    lineup = forecast.Predictor(3, freq="h").candidates(_hours(20), windows=2)
    assert set(lineup) == {"ridge", "extra_trees", "naive"}
    # Weekly data has no usual season.
    weeks = _history(60).assign(
        ds=pd.date_range("2024-01-07", periods=60, freq="W")
    )
    lineup = forecast.Predictor(3, freq="W").candidates(weeks, windows=2)
    assert set(lineup) == {"ridge", "extra_trees", "naive"}
    # The model learns from half of the 54 weeks, and lag 52 takes too many.
    assert lineup["ridge"].spec.lags == (1, 2, 3, 4, 5, 6, 7, 8, 12)


def test_calibration_rows_do_not_inflate_usable_history():
    fit = forecast.Predictor(3).fit(
        _history(15), preset="fast", windows=2, calibration_windows=1
    )
    assert set(fit.model_names) == {"naive", "ridge", "ensemble"}
    assert len(fit.predict()) == 3


def test_custom_cutoff_limits_history():
    data = _history()
    fit = forecast.Predictor(3).fit(
        data, preset="fast", cutoffs=[data.ds.iloc[4]]
    )
    assert set(fit.model_names) == {"naive", "ridge", "ensemble"}
    assert len(fit.predict()) == 3


def test_weighted_short_past_features():
    history = _history(12).assign(confidence=1.0, signal=np.arange(12))
    fit = forecast.Predictor(
        3, sample_weight="confidence", past=("signal",)
    ).fit(history, windows=2, preset="fast")
    assert set(fit.model_names) == {"ridge", "ensemble"}
    assert len(fit.predict()) == 3


def test_staggered_uses_each_groups_history():
    data = pd.concat([_history(12), _history(30, "b")], ignore_index=True)
    fit = forecast.StaggeredPredictor(forecast.Predictor(3)).fit(
        data, windows=2, preset="balanced"
    )
    result = fit.predict()
    assert result.groupby("unique_id").size().to_dict() == {"a": 3, "b": 3}


@pytest.mark.parametrize("preset", ["unsupported", [], 0])
def test_invalid_preset(preset):
    with pytest.raises(ValueError, match="preset"):
        forecast.Predictor(3).fit(_history(), windows=2, preset=preset)


def test_explicit_recipes_are_exclusive():
    with pytest.raises(ValueError, match="either models or preset"):
        forecast.Predictor(3).fit(
            _history(), models={"base": forecast.model("naive")}, preset="fast"
        )


def test_short_neural():
    pytest.importorskip("torch")
    fit = forecast.Predictor(3).fit(_history(12), windows=2, preset="neural")
    assert len(fit.predict()) == 3
    with pytest.raises(ValueError, match="Insufficient released history"):
        forecast.Predictor(3).fit(_history(7), windows=2, preset="neural")


def test_delayed_history_limits_presets():
    frame = _history(12)
    frame["available_at"] = frame.ds
    frame.loc[4:5, "available_at"] = frame.ds.iloc[8]
    fit = forecast.Predictor(3).fit(frame, windows=2, preset="fast")
    assert set(fit.model_names) == {"naive", "ridge", "ensemble"}
    assert len(fit.predict()) == 3


def test_later_delays_limit_direct_lags():
    frame = _history(17)
    frame["available_at"] = frame.ds
    frame.loc[11:13, "available_at"] = frame.ds.iloc[14]
    fit = forecast.Predictor(3).fit(frame, windows=2, preset="comprehensive")
    assert "direct_ridge" in fit.model_names
    assert len(fit.predict()) == 3


def test_preview_respects_calibration_and_is_independent():
    predictor = forecast.Predictor(3)
    data = _history(15)
    options = dict(preset="fast", windows=2, calibration_windows=1)
    preview = predictor.candidates(data, **options)
    assert set(preview) == {"naive", "ridge"}
    del preview["naive"]
    assert set(predictor.candidates(data, **options)) == {"naive", "ridge"}
    predictor.fit(data, exclude=["naive"], **options)
    assert set(predictor.model_names) == {"ridge", "ensemble"}
    expected = predictor.predict()
    predictor.fit(data, models=preview, windows=2, calibration_windows=1)
    pd.testing.assert_frame_equal(predictor.predict(), expected)


@pytest.mark.parametrize(
    "exclude",
    ["naive", ["NAIVE"], ["naive", "naive"], ["ridge", None], ["gru"], False],
)
def test_exclude_rejects_ambiguous_or_unknown_names(exclude):
    predictor = forecast.Predictor(3)
    with pytest.raises(ValueError, match="exclude"):
        predictor.candidates(_history(), preset="fast", exclude=exclude)


def test_predictor_filters_custom_models_before_any_fit():
    predictor = forecast.Predictor(3)
    data = _history()
    models = predictor.candidates(data, windows=2)
    predictor.fit(data, models=models, windows=2, exclude=["extra_trees"])
    assert set(models) == _FAST | {"extra_trees"}
    assert set(predictor.model_names) == _FAST | {"ensemble"}
    with pytest.raises(ValueError, match="every available"):
        predictor.fit(data, models=models, windows=2, exclude=list(models))
    assert len(predictor.predict()) == 3


def test_staggered_exclusion_can_be_conditional_on_history():
    panel = pd.concat([_history(12), _history(30, "b")])
    predictor = forecast.StaggeredPredictor(forecast.Predictor(3), pool=False)
    predictor.fit(panel, preset="fast", exclude=["seasonal"], windows=2)
    assert set(predictor.leaderboard()["model"]) == {
        "naive",
        "ridge",
        "ensemble",
    }
    assert len(predictor.predict()) == 6
