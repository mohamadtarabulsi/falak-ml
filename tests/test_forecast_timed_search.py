# SPDX-License-Identifier: SUL-1.0
"""A time limit tries quick models first and names the ones it left out."""

import itertools

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _budget
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _timed_search

pytest.importorskip("sklearn")


def _panel(rows=40):
    """Builds two weekly cycles at different levels."""
    days = np.arange(rows)
    noise = np.random.default_rng(7).normal(0, 0.5, (2, rows))
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range("2025-01-01", periods=rows),
                "y": level + 3 * np.sin(2 * np.pi * days / 7) + noise[i],
            }
        )
        for i, (name, level) in enumerate({"a": 10, "b": 30}.items())
    )


def _fit(preset="high_quality", **options):
    """Leaves out the slowest model to keep the tests quick."""
    exclude = ["direct_hist_boosting"] if preset else []
    return forecast.Predictor(3, metric="mae").fit(
        _panel(), preset=preset, exclude=exclude, windows=2, **options
    )


@pytest.mark.parametrize("preset", ["high_quality", None])
def test_generous_limit_changes_nothing(preset, tmp_path):
    usual, timed = _fit(preset), _fit(preset, time_limit=1e6)
    assert timed.search_report.stopped_by is None
    assert timed.model_names == usual.model_names
    assert timed.choice == usual.choice
    pd.testing.assert_frame_equal(timed.leaderboard(), usual.leaderboard())
    pd.testing.assert_frame_equal(timed.predict(), usual.predict())
    pd.testing.assert_frame_equal(
        timed.validation_predictions(), usual.validation_predictions()
    )
    timed.save(tmp_path / "timed.zip")
    opened = forecast.Predictor.load(tmp_path / "timed.zip")
    pd.testing.assert_frame_equal(opened.predict(), usual.predict())


def test_limit_reaches_pooled_models_before_slow_searches(monkeypatch):
    # The clock moves by one second per look, so five models fit.
    clock = itertools.count()
    monkeypatch.setattr(_budget, "perf_counter", clock.__next__)
    with pytest.warns(
        UserWarning,
        match="after 9 seconds. Not tried: dynamic_theta, extra_trees, "
        "auto_ets. Raise time_limit",
    ) as caught:
        fit = _fit(time_limit=11)
    assert len(caught) == 1 and caught[0].filename == __file__
    pooled = ("ridge", "hist_boosting", "direct_ridge")
    assert fit.model_names == ("naive", "seasonal", *pooled, "ensemble")
    assert fit.search_report.completed == 5
    assert len(fit.predict()) == 6


def test_limit_keeps_the_order_of_your_own_models(monkeypatch):
    clock = itertools.count()
    monkeypatch.setattr(_budget, "perf_counter", clock.__next__)
    models = {
        "auto_ets": forecast.model("auto_ets"),
        "ridge": forecast.regression(),
        "naive": forecast.model("naive"),
    }
    with pytest.warns(UserWarning, match="Not tried: ridge, naive"):
        fit = forecast.Predictor(3).fit(
            _panel(), models, windows=2, time_limit=1
        )
    assert fit.model_names == ("auto_ets", "ensemble")


def test_patience_stops_without_a_warning():
    fit = _fit(time_limit=1e6, patience=1)
    assert fit.search_report.stopped_by == "patience"


def test_every_preset_model_has_a_place():
    # pylint: disable=protected-access
    known = {
        name for preset in presets._NAMES for name in presets.names(preset)
    }
    assert known <= set(_timed_search._QUICK_FIRST)
