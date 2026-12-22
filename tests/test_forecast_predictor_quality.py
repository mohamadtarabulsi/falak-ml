# SPDX-License-Identifier: SUL-1.0
"""Tests for the quality presets and date-based automatic validation cadence."""

from pathlib import Path

import pandas as pd
import pytest

from falak_ml import forecast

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
