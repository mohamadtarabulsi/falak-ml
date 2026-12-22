# SPDX-License-Identifier: SUL-1.0
"""Tests frozen per-series decision limits on readings and forecast errors."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _stream(values, *, uid="s"):
    dates = pd.date_range("2025-01-01", periods=len(values))
    return pd.DataFrame(
        {"unique_id": uid, "ds": dates, "available_at": dates, "x": values}
    )


def test_quantiles_use_only_released_nonmissing_scores():
    data = _stream([0, 4, np.nan, 8, 1000, 4, 3, 7, 1, 6, None, -100])
    data.loc[4, "available_at"] = data.loc[5, "ds"]
    fitted = forecast.fit_signal_limits(
        data,
        column="x",
        as_of="2025-01-06",
        lower=0.25,
        upper=0.75,
        min_history=3,
    )
    assert isinstance(fitted, forecast.SignalLimits)
    assert fitted.series == ("s",)
    assert fitted.limits.to_dict("records") == [
        {"unique_id": "s", "lower": 2, "upper": 6, "n_history": 3}
    ]
    copied = fitted.limits
    copied.loc[0, "lower"] = -1000
    assert fitted.limits.lower.iat[0] == 2
    output = fitted.detect(data)
    assert output.direction.tolist() == [
        "inside",
        "inside",
        "above",
        "below",
        "inside",
        "inconclusive",
        "below",
    ]
    assert output.is_anomaly.tolist() == [
        False,
        False,
        True,
        True,
        False,
        pd.NA,
        True,
    ]
    with pytest.raises(ValueError, match="Too few"):
        forecast.fit_signal_limits(
            data, column="x", as_of="2025-01-06", min_history=4
        )


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, (0.04, 3.96)),
        ({"method": "iqr"}, (-2, 6)),
        ({"method": "iqr", "lower": 2, "upper": 0.5}, (-3, 4)),
        ({"method": "iqr", "upper": 0}, (np.nan, 3)),
        ({"method": "iqr", "lower": 0}, (1, np.nan)),
        ({"upper": 0.5}, (np.nan, 2)),
        ({"lower": 0.5}, (2, np.nan)),
    ],
)
def test_default_and_asymmetric_learned_limits(kwargs, expected):
    data = _stream([0, 1, 2, 3, 4])
    fitted = forecast.fit_signal_limits(
        data, column="x", as_of="2025-01-06", min_history=5, **kwargs
    )
    np.testing.assert_allclose(
        fitted.limits[["lower", "upper"]].to_numpy()[0], expected
    )
    assert fitted.detect(data).empty
    assert fitted.events(data).empty


def test_fixed_limits_by_id_and_one_sided_abstentions():
    data = pd.concat(
        [_stream([None, 6, -10, 7], uid=8), _stream([1, 2, 1, 30], uid=2)]
    )
    fitted = forecast.fit_signal_limits(
        data,
        column="x",
        as_of="2025-01-02",
        method="fixed",
        lower={2: 2, 8: None},
        upper={8: 6, 2: None},
    )
    assert fitted.series == (2, 8)
    assert fitted.limits.n_history.tolist() == [1, 0]
    assert fitted.detect(data).direction.tolist() == [
        "inside",
        "below",
        "inside",
        "inside",
        "inside",
        "above",
    ]
    assert fitted.events(data, vote="any").is_anomaly.tolist() == [
        False,
        True,
        True,
    ]
    assert fitted.events(data, vote="all").is_anomaly.tolist() == [
        False,
        False,
        False,
    ]


def test_unreleased_text_and_future_dates_do_not_affect_earlier_alerts():
    data = _stream([1, 2, "pending", 1, "future"])
    data.loc[2, "available_at"] = data.loc[4, "ds"]
    fitted = forecast.fit_signal_limits(
        data, column="x", as_of="2025-01-03", min_history=2
    )
    output = fitted.detect(data, as_of="2025-01-05")
    assert output.direction.tolist() == ["inconclusive", "below"]
    assert pd.isna(output.value.iat[0]) and pd.isna(output.available_at.iat[0])
    assert fitted.detect(data.iloc[2:], as_of="2025-01-04").value.isna().all()
    with pytest.raises(ValueError):
        fitted.detect(data)


def test_forecast_origins_and_leads_define_the_holdout():
    data = _stream([0, 1, 2, 3, 4, 5])
    rows = data.assign(
        model="m", actual=data.x, prediction=1.0, origin=data.ds, horizon=1
    )
    longer = rows.assign(
        origin=rows.ds - pd.Timedelta(days=1), prediction=2.0, horizon=2
    )
    others = rows.assign(prediction=999, model="other")
    runs = pd.concat([rows, longer, others])
    fitted = forecast.fit_signal_limits(
        runs, model="m", horizon=2, as_of="2025-01-04", min_history=3
    )
    assert fitted.limits.lower.iat[0] == pytest.approx(-1.98)
    output = fitted.detect(runs)
    assert output.origin.tolist() == list(data.ds.iloc[3:5])
    assert output.value.tolist() == [2.0, 3.0]
    assert output.is_anomaly.all()
    delayed = runs.assign(
        actual=np.where(runs.ds >= data.ds.iat[3], 123.0, runs.actual)
    )
    assert fitted == forecast.fit_signal_limits(
        delayed, model="m", horizon=2, as_of="2025-01-04", min_history=3
    )


def test_trained_regression_to_released_event_scores():
    dates = pd.date_range("2025-01-01", periods=50)
    values = 20.0 + np.sin(np.arange(len(dates)))
    values[-1] -= 100
    inputs = pd.concat(
        [
            pd.DataFrame(
                {
                    "ds": dates,
                    "y": values + hour,
                    "available_at": dates + pd.Timedelta(hours=hour),
                    "unique_id": name,
                }
            )
            for hour, name in [(1, "west"), (4, "east")]
        ]
    )
    result = forecast.run(
        inputs,
        {"ridge": forecast.regression(lags=(1, 2, 7))},
        horizon=1,
        windows=12,
        select=False,
        ensemble=False,
        level=None,
    )
    fitted = forecast.fit_signal_limits(
        result.backtest,
        model="ridge",
        as_of=dates[-2],
        method="iqr",
        min_history=10,
    )
    events = fitted.events(result.backtest, vote="all")
    assert events.is_anomaly.iat[-1]
    assert events.available_at.iat[-1] == dates[-1] + pd.Timedelta(hours=4)
    assert fitted.detect(result.backtest).direction.iloc[1::2].eq("below").all()
    truth = pd.DataFrame(
        {
            "ds": dates[-1:],
            "is_anomaly": [True],
            "available_at": dates[-1:] + pd.Timedelta(hours=7),
        }
    )
    scores = forecast.score_alerts(
        events, truth, as_of=dates[-1] + pd.Timedelta(days=1)
    )
    assert scores.tp.iat[0] == 1
    assert scores.n_unlabeled.iat[0] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"upper": np.inf},
        {"lower": True},
        {"upper": [1]},
        {"lower": 0.7, "upper": 0.6},
        {"upper": 1.1},
        {"method": "iqr", "upper": -1},
        {"method": "fixed"},
        {"method": "other"},
        {"upper": {"other": 0.9}},
        {"lower": {"s": None}},
        {"horizon": 0},
        {"horizon": 2},
        {"column": " "},
        {"column": None},
        {"column": "absent"},
        {"min_history": False},
        {"as_of": "2025-01-04T00:00Z"},
    ],
)
def test_invalid_limits(kwargs):
    params = {"column": "x", "as_of": "2025-01-04", "min_history": 1}
    with pytest.raises(ValueError):
        forecast.fit_signal_limits(_stream([1, 2, 3]), **(params | kwargs))


def test_overflow_and_inconsistent_monitoring_rows():
    with pytest.raises(ValueError, match="float64"):
        forecast.fit_signal_limits(
            _stream([-1e308, 1e308]),
            column="x",
            method="iqr",
            min_history=2,
            as_of="2025-01-03",
        )
    data = _stream([0, 1, 2, 3]).assign(horizon=2)
    fitted = forecast.fit_signal_limits(
        data, horizon=2, min_history=2, as_of="2025-01-03", column="x"
    )
    with pytest.raises(ValueError, match="later"):
        fitted.detect(data, as_of=fitted.as_of)
    with pytest.raises(ValueError, match="Unexpected series"):
        fitted.detect(data.assign(unique_id="unseen"))
    with pytest.raises(ValueError, match="horizon"):
        fitted.detect(data.drop(columns="horizon"))
    delayed = data.assign(available_at=data.ds + pd.Timedelta(days=5))
    with pytest.raises(ValueError, match="Duplicate"):
        fitted.detect(pd.concat([delayed, delayed]), as_of="2025-01-05")


def test_ambiguous_unreleased_schedule_rejected_before_voting():
    readings = _stream([1, 2])
    fitted = forecast.fit_signal_limits(
        readings, column="x", as_of="2025-01-03", min_history=2
    )
    dates = pd.date_range("2025-01-03", periods=2)
    pending = readings.assign(
        origin=dates, ds=dates[-1], available_at=pd.Timestamp("2025-01-06")
    )
    with pytest.raises(ValueError, match="Duplicate targets"):
        fitted.detect(pending, as_of="2025-01-05")
