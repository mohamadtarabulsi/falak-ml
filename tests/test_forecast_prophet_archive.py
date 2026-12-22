# SPDX-License-Identifier: SUL-1.0
"""Check calendar handling through the saved predictor and rolling folds."""

import datetime

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes as recipes

# Prophet 1.6 calls pandas with an argument that pandas 3.1 deprecates.
pytestmark = pytest.mark.filterwarnings("ignore:The inplace keyword")


def _calendar():
    return pd.DataFrame(
        {
            "holiday": "launch",
            "ds": pd.date_range("2024-01-01", periods=7, freq="6D"),
            "lower_window": -1,
            "upper_window": 1,
            "prior_scale": 5.0,
        }
    )


def _data():
    time = np.arange(36)
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2024-01-01", periods=len(time)),
            "y": 20 + time * 0.2 + 30 * (time % 6 == 0),
        }
    )


@pytest.mark.parametrize(
    "options",
    [
        {"changepoints": pd.date_range("2024-01-03", periods=3, freq="10D")},
        {
            "changepoint_range": (
                datetime.date(2024, 1, 3),
                np.datetime64("2024-01-25"),
            )
        },
    ],
)
def test_saved_calendar_preserves_event_effect(options, tmp_path):
    """The next launch is outside the training frame but inside the recipe."""
    pytest.importorskip("prophet")
    holidays = _calendar()
    recipe = forecast.prophet(
        holidays=holidays,
        weekly_seasonality=False,
        interval_width=0.8,
        **options,
    )
    holidays.loc[6, "ds"] += pd.Timedelta(2, "D")
    predictor = forecast.Predictor(2).fit(
        _data(), {"events": recipe}, windows=2
    )
    expected = predictor.predict()
    np.testing.assert_allclose(expected.prediction, [57.2, 27.4], atol=0.3)
    path = tmp_path / "model.fv"
    predictor.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(expected, loaded.predict())


@pytest.mark.parametrize(
    "options",
    [
        {"changepoints": ["2024-01-31"]},
        {"changepoint_range": ("2024-01-31", "2024-02-05")},
    ],
)
def test_automatic_origins_cover_calendar(options):
    """Only folds containing the specified trend break can train."""
    pytest.importorskip("prophet")
    recipe = forecast.prophet(**options)
    saved = recipes.encode(recipe)
    assert recipes.encode(recipes.decode(saved)) == saved
    data = _data()
    fit = forecast.Predictor(2).fit(data, {"trend": recipe}, windows="auto")
    assert set(fit.validation_predictions().origin) == set(data.ds[32::2])


def test_automatic_planner_checks_minimum_and_overlap():
    """Require two observations and at least one actual date in a range."""
    predictor = forecast.Predictor(2)
    with pytest.raises(ValueError, match="at least 2 released rows"):
        predictor.fit(_data()[:3], {"m": forecast.prophet()}, windows="auto")
    model = forecast.prophet(
        changepoint_range=("2024-01-03 04:00", "2024-01-03 05:00")
    )
    with pytest.raises(ValueError, match="covering changepoints"):
        predictor.fit(_data(), {"m": model}, windows="auto")
    assert recipes.covers_changepoints(forecast.prophet(), _data().ds)


@pytest.mark.parametrize(
    "options",
    [
        {"holidays": {}},
        {"holidays": _calendar().drop(columns="upper_window")},
        {"holidays": _calendar().assign(tag="extra")},
        {"holidays": _calendar().assign(holiday=" ")},
        {"holidays": _calendar().assign(lower_window=1)},
        {"holidays": _calendar().assign(prior_scale=0)},
        {"holidays": _calendar().assign(prior_scale=np.arange(1, 8))},
        {"holidays": _calendar().assign(ds=pd.NaT)},
        {"changepoints": "2024-01-02"},
        {"changepoints": [2]},
        {"changepoints": ["2024-01-03T00:00:00Z"]},
        {"changepoint_range": ("2024-02-01", "2024-01-01")},
        {"changepoint_range": 1.2},
        {"unknown_option": 2},
    ],
)
def test_unsupported_calendar_is_rejected_before_fit(options):
    """Reject calendars that cannot be reconstructed without ambiguity."""
    assert not recipes.is_local(forecast.prophet(**options))


def test_point_archive_rejects_draws_and_non_column_holidays():
    """Do not accept draws or implicit row-oriented calendar formats."""
    assert not recipes.is_local(forecast.prophet_samples())
    descriptor = recipes.encode(forecast.prophet(holidays=_calendar()))
    descriptor["parameters"]["holidays"] = [{"holiday": "launch"}]
    with pytest.raises(ValueError, match="Invalid local forecast descriptor"):
        recipes.decode(descriptor)


def test_calendar_and_regressor_descriptors_round_trip():
    """Store the numeric feature settings alongside dates and windows."""
    recipe = forecast.prophet(
        regressors={"price": {"prior_scale": 2.0}},
        holidays=_calendar(),
        changepoint_range=("2024-01-02", "2024-02-01"),
    )
    saved = recipes.encode(recipe)
    assert saved["parameters"]["regressors"]["price"]["prior_scale"] == 2
    assert recipes.encode(recipes.decode(saved)) == saved
