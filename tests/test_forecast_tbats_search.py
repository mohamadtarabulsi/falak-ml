# SPDX-License-Identifier: SUL-1.0
"""Checks the fast TBATS search and which engine a model gets."""

import importlib.util
import sys
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _tbats_search

_WEEK = np.array([5.0, 6, 8, 7, 12, 20, 3])


def _sales(length=70, seed=0):
    """Makes daily sales with a weekly cycle, a trend and related errors."""
    noise = np.random.default_rng(seed).normal(0, 1, length)
    for day in range(1, length):
        noise[day] += 0.6 * noise[day - 1]
    time = np.arange(length)
    return 40 + _WEEK[time % 7] + 0.1 * time + noise


def _table(values):
    """Makes one daily series."""
    days = pd.date_range("2024-01-01", periods=len(values))
    return pd.DataFrame({"ds": days, "y": values})


def _engine(model):
    """Returns the engine that a saved file would name."""
    return _local_recipes.encode(model)["parameters"]["engine"]


@pytest.mark.parametrize("installed", [False, True])
def test_engine_follows_the_settings(monkeypatch, installed):
    """Only whole periods and shared options go to StatsForecast."""
    found = object() if installed else None
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: found)
    fast = "statsforecast" if installed else "tbats"
    assert _engine(forecast.tbats([7])) == fast
    options = {"use_box_cox": False, "box_cox_bounds": (0, 0.5), "n_jobs": 1}
    assert _engine(forecast.tbats([7, 30], **options)) == fast
    assert _engine(forecast.tbats([7], engine="tbats")) == "tbats"
    for periods, options in (
        ([7, 365.25], {}),
        ([], {}),
        ([7], {"n_jobs": 2}),
        ([7], {"show_warnings": False}),
    ):
        assert _engine(forecast.tbats(periods, **options)) == "tbats"
    named = forecast.tbats([7], engine="statsforecast")
    assert _engine(named) == "statsforecast"


def test_saved_models_keep_their_engine():
    """A file without an engine came from the tbats package."""
    old = {"name": "tbats", "parameters": {"periods": [7.0], "n_jobs": 1}}
    assert _engine(_local_recipes.decode(old)) == "tbats"
    for engine in ("tbats", "statsforecast"):
        saved = _local_recipes.encode(forecast.tbats([7], engine=engine))
        again = _local_recipes.encode(_local_recipes.decode(saved))
        assert again == saved


@pytest.mark.parametrize(
    ("periods", "options", "message"),
    [
        ([7], {"engine": "fast"}, "engine must be"),
        ([7.5], {"engine": "statsforecast"}, "whole numbers"),
        ([], {"engine": "statsforecast"}, "one or more periods"),
        (
            [7],
            {"engine": "statsforecast", "show_warnings": True},
            "no show_warnings",
        ),
    ],
)
def test_engine_errors_say_what_to_do(periods, options, message):
    """Each message ends with a setting that works."""
    with pytest.raises(ValueError, match=message):
        forecast.tbats(periods, **options)


def test_missing_statsforecast_names_the_extra(monkeypatch):
    """The hint names the extra and not the inner module."""
    monkeypatch.setitem(sys.modules, "statsforecast", None)
    monkeypatch.delitem(sys.modules, "statsforecast.models", raising=False)
    model = forecast.tbats([7], engine="statsforecast")
    with pytest.raises(ImportError, match=r"falak-ml\[statsforecast\]"):
        forecast.predict(_table(_sales()), {"x": model}, horizon=2)


class _Recorder:
    """Stands for AutoTBATS and prefers a damped trend without Box-Cox."""

    calls: list[dict] = []

    def __init__(self, **settings):
        self.settings = settings
        self.model_: dict = {}

    def fit(self, target):
        """Notes the settings of this search."""
        self.calls.append(self.settings)
        self.model_ = {
            "last": target[-1],
            "description": {
                "use_boxcox": False,
                "use_trend": True,
                "use_damped_trend": True,
            },
        }
        return self

    def predict(self, horizon):
        """Repeats the last value."""
        return {"mean": np.full(horizon, self.model_["last"])}


def test_box_cox_is_chosen_before_the_errors():
    """The second step fixes Box-Cox and leaves the trend open."""
    provider = types.SimpleNamespace(AutoTBATS=_Recorder)
    options = {"seasonal_periods": (7.0,), "n_jobs": 1}
    shared = {
        "season_length": [7],
        "bc_lower_bound": 0.0,
        "bc_upper_bound": 1.0,
    }
    _Recorder.calls.clear()
    result = _tbats_search.predict(provider, _sales(), 3, options)
    np.testing.assert_array_equal(result, np.full(3, _sales()[-1]))
    assert _Recorder.calls == [
        {**shared, "use_arma_errors": False},
        {**shared, "use_boxcox": False, "use_arma_errors": True},
    ]
    # Values of zero rule out Box-Cox, so one search is enough.
    _Recorder.calls.clear()
    zeros = np.maximum(_sales() - 45, 0)
    _tbats_search.predict(provider, zeros, 3, options)
    assert _Recorder.calls == [{**shared, "use_arma_errors": True}]
    _Recorder.calls.clear()
    options |= {"use_arma_errors": False, "box_cox_bounds": (0, 0.5)}
    _tbats_search.predict(provider, _sales(), 3, options)
    shared["bc_upper_bound"] = 0.5
    assert _Recorder.calls == [{**shared, "use_arma_errors": False}]
    # A constant series needs no search.
    _Recorder.calls.clear()
    flat = _tbats_search.predict(provider, np.full(9, 4.0), 2, options)
    assert flat.tolist() == [4, 4] and not _Recorder.calls


def test_fixed_settings_match_the_provider():
    """Without a second step the forecast is that of AutoTBATS."""
    models = pytest.importorskip("statsforecast.models")
    values = _sales()
    options = {"use_box_cox": False, "use_arma_errors": False}
    model = forecast.tbats([7], engine="statsforecast", **options)
    rows = forecast.predict(_table(values), {"x": model}, horizon=9)
    original = models.AutoTBATS(
        season_length=[7], use_boxcox=False, use_arma_errors=False
    )
    expected = original.forecast(y=values, h=9)["mean"]
    np.testing.assert_allclose(rows["prediction"], expected)


@pytest.mark.parametrize("floor", [0, 45])
def test_full_search_follows_the_week(floor):
    """Related errors and days without sales give a usable forecast."""
    values = np.maximum(_sales() - floor, 0)
    pytest.importorskip("statsforecast")
    model = forecast.tbats([7], engine="statsforecast")
    rows = forecast.predict(_table(values[:-7]), {"x": model}, horizon=7)
    error = np.abs(rows["prediction"].to_numpy() - values[-7:]).mean()
    assert error < 0.5 * np.abs(values[-7:] - values[-8]).mean()


def test_failure_names_the_series_and_the_next_step():
    """A search without any finite model points to the fallback."""

    class Broken(_Recorder):
        """Finds no model."""

        def fit(self, target):
            """Leaves the criterion infinite, as AutoTBATS does."""
            self.model_ = {"aic": np.inf}
            return self

    provider = types.SimpleNamespace(AutoTBATS=Broken)
    with pytest.raises(ValueError, match="no TBATS model"):
        _tbats_search.predict(
            provider, _sales(), 3, {"seasonal_periods": (7.0,)}
        )
