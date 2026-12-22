# SPDX-License-Identifier: SUL-1.0
"""Exercise fixed covariate roles throughout the predictor lifecycle."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast

_ROLES = dict(
    static=("size",),
    known=("offer",),
    categorical=("region",),
    sample_weight="volume",
    known_by_horizon={2: ()},
    metric="rmse",
)


def _sales():
    """Builds a two-store panel with release metadata and unequal starts."""
    path = Path(__file__).parents[1] / "examples" / "daily.csv"
    rows = pd.read_csv(path, parse_dates=["ds"])
    day = rows.groupby("unique_id").cumcount()
    east = rows.unique_id == "east"
    rows = rows.assign(
        visitors=rows.y * 3 + day % 4,
        region=rows.unique_id,
        size=np.where(east, 50, 100),
        volume=np.where(day % 7 == 0, 5.0, 1.0),
        offer=day % 9,
        known_at=pd.Timestamp("2024-12-20"),
        available_at=rows.ds + pd.Timedelta(hours=12),
        calls=day % 5,
        ticket=day + 10000,
        note="internal",
    )
    return rows[east | (day >= 4)]


def _predictor(data):
    return forecast.Predictor.from_history(
        data, 2, ignore=("note", "ticket"), **_ROLES
    )


def _explicit():
    return forecast.Predictor(2, past=("visitors", "calls"), **_ROLES)


def test_discovery_freezes_order_and_routing(tmp_path):
    """The same release-aware validation and deployment apply to both APIs."""
    rows = _sales()
    train = rows.iloc[:-4].sample(frac=1, random_state=7)
    train.index.name = "ds"
    expected = train.copy()
    future = rows.iloc[-4:][["unique_id", "ds", "offer", "known_at"]]
    discovered = _predictor(train)
    pd.testing.assert_frame_equal(train, expected)
    assert not discovered.is_fit
    assert discovered.input_schema == _explicit().input_schema
    schema = discovered.input_schema
    schema["past"] = ()
    schema["known_by_horizon"].clear()
    assert discovered.input_schema == _explicit().input_schema

    recipe = forecast.regression(strategy="direct")
    reference = _explicit().fit(train, {"ridge": recipe}, windows=2)
    reordered = train[train.columns[::-1]].assign(later_column="x")
    discovered.fit(reordered, {"ridge": recipe}, windows=2)
    pd.testing.assert_frame_equal(
        discovered.validation_predictions(), reference.validation_predictions()
    )
    path = tmp_path / "sales.falak"
    discovered.save(path)
    restored = forecast.Predictor.load(path)
    assert restored.input_schema == reference.input_schema
    pd.testing.assert_frame_equal(
        restored.predict(future), reference.predict(future)
    )
    with pytest.raises(ValueError, match="calls"):
        restored.update(rows.drop(columns="calls"))
    assert restored.origin == reference.origin


def _median(level):
    return ensemble.GradientBoostingRegressor(
        loss="quantile", alpha=level, n_estimators=6, random_state=1
    )


def test_quantile_selection_keeps_observed_inputs_historical():
    rows = _sales()
    rows = rows[rows.ds >= rows.groupby("unique_id").ds.min().max()]
    training = rows.iloc[:-4]
    predictor = _predictor(training)
    forecast_data = rows.copy()
    held_out = forecast_data.index[-4:]
    forecast_data.loc[held_out, ["y", "volume", "calls", "visitors"]] = np.nan
    native = forecast.quantile_regression(
        (0.5,), estimator_factory=_median, strategy="stacked", lags=(1, 2)
    )

    def select(policy):
        return policy.fit_quantiles(
            forecast_data,
            {"median": native},
            quantiles=(0.5,),
            windows=2,
            ensemble=False,
        )

    result = select(predictor)
    expected = select(_explicit())
    pd.testing.assert_frame_equal(result.validation, expected.validation)
    pd.testing.assert_frame_equal(result.future, expected.future)
    assert not predictor.is_fit


def test_discovery_keeps_numeric_csv_features_and_checks_calendar(tmp_path):
    rows = _sales().query("unique_id == 'east'")[["ds", "y", "calls"]]
    rows = rows.iloc[::2]
    source = tmp_path / "orders.csv"
    rows.to_csv(source, index=False)
    predictor = forecast.Predictor.from_history(source, 2)
    assert predictor.input_schema["freq"] == "2D"
    assert predictor.input_schema["past"] == ("calls",)
    assert len(predictor.fit(source, windows=1).predict()) == 2
    with pytest.raises(ValueError, match="frequency"):
        forecast.Predictor.from_history(rows.iloc[:2], 1)
    short = forecast.Predictor.from_history(rows.iloc[:2], 1, freq="2D")
    assert short.input_schema["freq"] == "2D"
    with pytest.raises(ValueError, match="contiguous"):
        forecast.Predictor.from_history(rows, 1, freq="D")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"ignore": ("calls", "calls")}, "distinct"),
        ({"ignore": ("phantom",)}, "phantom"),
        ({"ignore": ("available_at",)}, "release"),
        ({"ignore": ("y",)}, "panel"),
        ({"ignore": ("calls",), "known": ("calls",)}, "distinct"),
        ({"static": ("calls",)}, "constant"),
        ({"past": ("calls",)}, "directly"),
        ({"sample_weight": "calls", "known": ("calls",)}, "distinct"),
        ({"known": ("calls",)}, "known_at"),
    ],
)
def test_ambiguous_or_missing_declarations(options, message):
    rows = _sales()[["unique_id", "ds", "y", "calls", "available_at"]]
    with pytest.raises(ValueError, match=message):
        forecast.Predictor.from_history(rows, 1, **options)


def test_discovery_refuses_to_guess_release_semantics():
    rows = _sales()
    with pytest.raises(ValueError, match="Declare known"):
        forecast.Predictor.from_history(rows, 2)
    with pytest.raises(ValueError, match="known_at must be strictly before"):
        _predictor(rows.assign(known_at=rows.ds.max() + pd.Timedelta(days=1)))
    with pytest.raises(ValueError, match="available_at"):
        _predictor(rows.assign(available_at=rows.ds - pd.Timedelta(hours=1)))
    with pytest.raises(ValueError, match="calls_at"):
        _predictor(rows.assign(calls_at=rows.ds))
    with pytest.raises(ValueError, match="prediction"):
        _predictor(rows.assign(prediction=rows.y))
    with pytest.raises(ValueError, match="calls requires finite"):
        _predictor(rows.assign(calls=np.nan))
    with pytest.raises(ValueError, match="note requires finite"):
        forecast.Predictor.from_history(rows, 2, **_ROLES)


def test_discovery_without_extras_rejects_unobserved_suffix():
    rows = _sales()[["unique_id", "ds", "y"]]
    assert forecast.Predictor.from_history(rows, 2).input_schema == (
        forecast.Predictor(2).input_schema
    )
    blank = rows.assign(y=rows.y.where(rows.ds < rows.ds.max()))
    with pytest.raises(ValueError, match="observed targets"):
        forecast.Predictor.from_history(blank, 2)
