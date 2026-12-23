# SPDX-License-Identifier: SUL-1.0
"""Tests for the quality presets and date-based automatic validation cadence."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _fit_costs
from falak_ml.forecast import _target_change

pytest.importorskip("sklearn")

_COMMON = {
    "naive",
    "seasonal",
    "ridge",
    "extra_trees",
    "hist_boosting",
    "direct_ridge",
}
_HIGH = _COMMON | {"auto_ets", "dynamic_theta", "direct_hist_boosting"}


@pytest.fixture(name="panel")
def _panel():
    return pd.read_csv(
        Path(__file__).parents[1] / "examples" / "daily.csv", parse_dates=["ds"]
    )


@pytest.mark.parametrize(
    ("preset", "choices"),
    [
        ("medium_quality", _COMMON | {"ets", "theta"}),
        ("high_quality", _HIGH),
        ("best_quality", _HIGH),
    ],
)
def test_candidates_fit_and_restore(preset, choices, panel, tmp_path):
    predictor = forecast.Predictor(2, metric="mae", direction_penalty=2)
    options = dict(preset=preset, windows=1)
    assert set(predictor.candidates(panel, **options)) == choices
    predictor.fit(panel, **options)
    assert set(predictor.model_names) == choices | {"ensemble"}
    assert predictor.validation_predictions().origin.nunique() == 1
    folder = tmp_path / "fitted"
    predictor.save(folder)
    loaded = forecast.Predictor.load(folder)
    pd.testing.assert_frame_equal(predictor.predict(), loaded.predict())
    pd.testing.assert_frame_equal(predictor.leaderboard(), loaded.leaderboard())


@pytest.mark.parametrize("name", ["hist_boosting", "direct_hist_boosting"])
def test_boosted_trees_follow_the_metric(name, tmp_path):
    """One day in five sells 100 instead of 10. The mean is 28."""
    rng = np.random.default_rng(3)
    data = pd.concat(
        pd.DataFrame(
            {
                "unique_id": item,
                "ds": pd.date_range("2025-01-01", periods=50),
                "y": np.where(rng.random(50) < 0.2, 100.0, 10.0),
            }
        )
        for item in range(30)
    )
    found = {}
    for metric in ("mae", "wape", "mase", "rmse"):
        predictor = forecast.Predictor(2, metric=metric)
        recipe = predictor.candidates(data, preset="high_quality")[name]
        predictor.fit(data, {name: recipe}, windows=1)
        predictor.save(tmp_path / metric, data_only=True)
        opened = forecast.Predictor.load(tmp_path / metric).refit_full()
        found[metric] = opened.predict()["prediction"].mean()
        assert found[metric] == predictor.predict()["prediction"].mean()
    assert max(found["mae"], found["wape"], found["mase"]) < 18
    assert 20 < found["rmse"] < 36


def test_best_quality_selects_origins_and_refit_spacing(panel):
    options = dict(preset="best_quality", exclude=sorted(_HIGH - {"ridge"}))
    auto = forecast.Predictor(2).fit(panel, **options)
    manual = forecast.Predictor(2).fit(
        panel, windows=5, validation_refit=2, **options
    )
    always = forecast.Predictor(2).fit(panel, validation_refit=True, **options)
    predictions = auto.validation_predictions()
    pd.testing.assert_frame_equal(predictions, manual.validation_predictions())
    assert not predictions.equals(always.validation_predictions())


def test_auto_counts_dates_once_for_id_cutoffs(panel):
    dates = panel.ds.drop_duplicates().iloc[-10::2]
    pairs = panel.loc[panel.ds.isin(dates), ["unique_id", "ds"]].rename(
        columns={"ds": "origin"}
    )
    assert len(pairs) == 10
    options = dict(cutoffs=pairs, models={"ridge": forecast.regression()})
    auto = forecast.Predictor(2).fit(panel, validation_refit="auto", **options)
    manual = forecast.Predictor(2).fit(panel, validation_refit=2, **options)
    pd.testing.assert_frame_equal(
        auto.validation_predictions(), manual.validation_predictions()
    )


def test_tuning_suffix_takes_precedence(panel):
    start = panel.ds.drop_duplicates().iloc[-4]
    fitted = forecast.Predictor(2).fit(
        panel[panel.ds < start],
        preset="best_quality",
        tuning_data=panel[panel.ds >= start],
        exclude=sorted(_HIGH - {"ridge"}),
    )
    assert set(fitted.validation_predictions().origin) == {
        start,
        start + pd.Timedelta(2, "D"),
    }


def test_short_series_constrain_local_models_and_leads(panel):
    with pytest.warns(UserWarning, match="Left out: auto_ets, dynamic_theta"):
        fitted = forecast.Predictor(2).fit(
            panel.iloc[:8], preset="best_quality"
        )
    assert set(fitted.model_names) == {
        "naive",
        "ridge",
        "extra_trees",
        "hist_boosting",
        "ensemble",
    }
    assert fitted.validation_predictions().origin.nunique() == 1


def _weekly(series, length):
    """Sales that rise in the same weeks of every year."""
    dates = pd.date_range("2022-01-03", periods=length, freq="W-MON")
    peak = 30.0 * np.isin(dates.isocalendar().week, range(47, 52))
    noise = np.random.default_rng(5).normal(size=(series, length))
    return pd.DataFrame(
        {
            "unique_id": np.repeat([f"s{i}" for i in range(series)], length),
            "ds": np.tile(dates, series),
            "y": (100 + peak + noise).ravel(),
        }
    )


def test_weekly_presets_also_try_the_time_of_the_year(panel):
    """The trees with a calendar join the comparison, as past dates decide."""
    dated = {"extra_trees_calendar", "hist_boosting_calendar"}
    data = _weekly(3, 60)
    predictor = forecast.Predictor(4, freq="W-MON")
    lineup = predictor.candidates(data, preset="high_quality")
    assert dated <= set(lineup)
    for name in dated:
        assert lineup[name].calendar
        assert not lineup[name.removesuffix("_calendar")].calendar
        assert _target_change.applied(lineup[name])
    assert not dated & set(predictor.candidates(data, preset="medium_quality"))
    daily = forecast.Predictor(2).candidates(panel, preset="high_quality")
    assert not dated & set(daily)
    known = forecast.Predictor(4, freq="W-MON", known=("price",))
    inputs = data.assign(price=1.0)
    assert not dated & set(known.candidates(inputs, preset="high_quality"))
    forecast.Predictor(2).fit(panel, preset="high_quality", exclude=[*dated])


def test_the_time_of_the_year_finds_a_yearly_peak():
    """A forecast into the peak of a third year sees it coming."""
    data = _weekly(20, 154)
    history = data[data["ds"] < "2024-11-18"]
    predictor = forecast.Predictor(4, freq="W-MON")
    lineup = predictor.candidates(history, preset="high_quality")
    names = ["hist_boosting", "hist_boosting_calendar"]
    predictor.fit(history, {name: lineup[name] for name in names}, windows=2)
    actual = data[data["ds"] >= "2024-11-18"]["y"].mean()
    dated = predictor.predict(model="hist_boosting_calendar")["prediction"]
    assert abs(dated.mean() - actual) < 8


@pytest.mark.parametrize(("length", "light"), [(60, False), (400, True)])
def test_forests_get_lighter_with_many_rows(length, light):
    """A large table trains each tree on a part of the rows."""
    data = _weekly(60, length)
    predictor = forecast.Predictor(4, freq="W-MON")
    lineup = predictor.candidates(data, preset="high_quality")
    for name in ("extra_trees", "extra_trees_calendar"):
        trees = lineup[name].estimator.estimator
        assert trees.bootstrap is light
        assert trees.min_samples_leaf == (3 if light else 2)


def test_models_of_changes_count_as_slow(panel):
    """Boosted trees that learn changes still train in other processes."""
    lineup = forecast.Predictor(2).candidates(panel, preset="high_quality")
    model = lineup["hist_boosting"].estimator
    assert isinstance(model, _target_change.Change)
    assert _fit_costs.one_fit(model) == _fit_costs.one_fit(model.estimator) > 0
    assert _fit_costs.one_fit(lineup["ridge"].estimator) == 0


def test_hourly_data_keeps_its_full_forest():
    """An hourly pattern has more to learn than a part of the rows shows."""
    data = _weekly(60, 400).assign(
        ds=np.tile(pd.date_range("2025-01-01", periods=400, freq="h"), 60)
    )
    lineup = forecast.Predictor(4, freq="h").candidates(
        data, preset="high_quality"
    )
    assert not lineup["extra_trees"].estimator.estimator.bootstrap
