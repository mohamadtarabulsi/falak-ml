# SPDX-License-Identifier: SUL-1.0
"""Native calendar fits, publication boundaries and temporal reconciliation."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_LAST = {"last": forecast.seasonal(1)}


def _daily(size=40):
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=size),
            "y": np.arange(1.0, size + 1.0),
        }
    )


def _panels(daily):
    return {
        "D": daily,
        "4D": forecast.aggregate_periods(daily, freq="D", target_freq="4D"),
    }


def _run(data, **kwargs):
    return forecast.mixed_run(
        data, _LAST, **{"anchor": "4D", "windows": 4, "horizon": 1, **kwargs}
    )


def test_variable_month_lengths_projection_and_marginal_calibration():
    daily = _daily(31 + 29 + 31 + 30)
    monthly = forecast.aggregate_periods(daily, freq="D", target_freq="MS")
    assert monthly["y"].iloc[1] == sum(range(32, 61))
    result = _run(
        {"D": daily, "MS": monthly},
        anchor="MS",
        windows=3,
        level=0.5,
        reconcile="ols",
        bottom="D",
    )
    assert isinstance(result, forecast.MixedRun)
    fine, coarse = result.at("D"), result.at("MS")
    assert isinstance(fine, forecast.Run)
    assert fine.backtest.groupby("origin").size().tolist() == [29, 31, 30]
    assert len(fine.future) == 31
    assert "actual" not in coarse.future
    assert "freq" not in coarse.backtest
    assert set(result.leaderboard["freq"]) == {"D", "MS"}
    assert result.leaderboard["n"].tolist() == [90, 3]
    for full in (result.backtest, result.future):
        for _, window in full.groupby("origin"):
            days = window[window["freq"] == "D"]
            month = window[window["freq"] == "MS"].iloc[0]
            raw = days["base_prediction"]
            shift = (month["base_prediction"] - raw.sum()) / (len(days) + 1)
            np.testing.assert_allclose(days["prediction"], raw + shift)
            assert days["prediction"].sum() == pytest.approx(month.prediction)
    expected = (coarse.backtest.actual - coarse.backtest.prediction).abs()
    live = coarse.future.iloc[0]
    assert live.n_calibration == 3
    assert live.upper - live.prediction == pytest.approx(expected.median())
    assert fine.future["n_calibration"].tolist() == [3] * 29 + [2, 1]
    assert coarse.leaderboard["mae"].item() == pytest.approx(expected.mean())
    with pytest.raises(ValueError, match="Unknown frequency"):
        result.at("Y")


def test_multilevel_least_squares_matches_dense_system_per_series_and_model():
    daily = _daily()
    daily = pd.concat(
        [
            daily.assign(unique_id="z"),
            daily.assign(unique_id="a", y=-2 * daily.y),
        ]
    )
    data = _panels(daily)
    data["2D"] = forecast.aggregate_periods(daily, freq="D", target_freq="2D")
    result = forecast.mixed_run(
        data,
        {**_LAST, "season": forecast.seasonal(2)},
        anchor="4D",
        horizon=2,
        windows=2,
        step=1,
        bottom="D",
        reconcile="ols",
        level=None,
    )
    assert "lower" not in result.future
    matrix = np.vstack(
        [
            np.eye(8),
            np.repeat(np.eye(2), 4, axis=1),
            np.repeat(np.eye(4), 2, axis=1),
        ]
    )
    for rows in (result.backtest, result.future):
        for _, group in rows.groupby(["origin", "unique_id", "model"]):
            observed = group["base_prediction"].to_numpy()
            expected = matrix @ np.linalg.lstsq(matrix, observed, rcond=None)[0]
            np.testing.assert_allclose(group["prediction"], expected)


def test_bottom_up_uses_only_fine_predictions():
    result = _run(_panels(_daily()), bottom="D", reconcile="bottom_up")
    coarse = result.at("4D").future.iloc[0]
    assert coarse.base_prediction == 37 + 38 + 39 + 40
    assert coarse.prediction == 4 * 40
    assert result.at("D").future["prediction"].tolist() == [40] * 4


def test_releases_at_origin_block_components_totals_and_calibration():
    daily = _daily()
    daily["available_at"] = daily["ds"]
    cutoff = daily["ds"].iloc[32]
    daily.loc[31, "available_at"] = cutoff
    data = _panels(daily)
    assert data["4D"]["available_at"].iloc[7] == cutoff
    result = _run(data, bottom="D", reconcile="ols", level=0.5)
    at_cutoff = result.backtest[result.backtest.origin == cutoff]
    assert (at_cutoff.bridge == 1).all()
    assert at_cutoff["n_calibration"].tolist() == [2, 2, 2, 1, 1]
    assert at_cutoff["reference"].tolist() == [31] * 4 + [25 + 26 + 27 + 28]
    daily.loc[31:, "y"] += 1000
    altered = _run(_panels(daily), bottom="D", reconcile="ols", level=0.5)
    rows = altered.backtest[altered.backtest.origin == cutoff]
    for name in ("prediction", "base_prediction", "upper", "lower"):
        pd.testing.assert_series_equal(at_cutoff[name], rows[name])


def test_independent_calendars_pass_known_covariates_and_native_history():
    data = _panels(_daily())
    data["4D"] = data["4D"].assign(unique_id="other")
    fine = _daily(44)
    fine.loc[40:, "y"] = np.nan
    data["D"] = fine.assign(price=10.0, known_at="2023-01-01")
    seen = []

    def model(history, future, *, freq):
        seen.append((len(history), len(future), freq))
        value = future["price"] if freq == "D" else -5
        return future.assign(prediction=value)

    options = dict(
        anchor="4D",
        horizon=1,
        windows=1,
        known={"D": ["price"]},
        max_history=3,
        level=None,
    )
    result = forecast.mixed_run(data, {"test": model}, **options)
    assert seen == [(3, 4, "D"), (3, 1, "4D")] * 2
    assert result.future["prediction"].tolist() == [10] * 4 + [-5]
    assert set(result.backtest["unique_id"]) == {"series", "other"}
    data["D"].loc[43, "known_at"] = "2024-02-10"
    with pytest.raises(ValueError, match="strictly before"):
        forecast.mixed_run(data, {"test": model}, **options)


@pytest.mark.parametrize(
    "freq, target, size, message",
    [
        ("D", "MS", 30, "complete periods"),
        ("2D", "3D", 12, "whole bottom"),
        ("D", "24h", 32, "coarser"),
        ("D", "h", 32, "frequency"),
        ("D", "", 32, "frequency"),
        ("D", "0D", 32, "frequency"),
    ],
)
def test_aggregate_rejects_partial_or_finer_windows(
    freq, target, size, message
):
    data = _daily(size)
    data["ds"] = pd.date_range("2024-01-01", periods=size, freq=freq)
    with pytest.raises(ValueError, match=message):
        forecast.aggregate_periods(data, freq=freq, target_freq=target)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"reconcile": "guess"}, "reconcile"),
        ({"reconcile": "ols"}, "bottom"),
        ({"bottom": "D"}, "bottom"),
        ({"anchor": "W"}, "anchor"),
        ({"known": {"W": ["x"]}}, "known"),
        ({"windows": 0}, "windows"),
        ({"horizon": 0}, "horizon"),
        ({"calibration_window": 3, "level": None}, "level"),
        ({"anchor": "D"}, "complete"),
    ],
)
def test_invalid_calendar_options(options, message):
    with pytest.raises(ValueError, match=message):
        _run(_panels(_daily()), **options)


def test_unaligned_histories_are_rejected():
    data = _panels(_daily())
    with pytest.raises(ValueError, match="two frequencies"):
        _run({"D": data["D"]})
    data["4D"] = data["4D"].iloc[:-1]
    with pytest.raises(ValueError, match="future date"):
        _run(data)


@pytest.mark.parametrize(
    "kind, message",
    [("id", "same IDs"), ("target", "must equal"), ("release", "precede")],
)
def test_inconsistent_totals_are_rejected(kind, message):
    data = _panels(_daily())
    target = data["4D"]
    if kind == "id":
        target["unique_id"] = "unknown"
    elif kind == "target":
        target.loc[0, "y"] += 1
    else:
        target["available_at"] = target["ds"]
    with pytest.raises(ValueError, match=message):
        _run(data, bottom="D", reconcile="ols")
