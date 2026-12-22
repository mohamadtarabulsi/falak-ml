# SPDX-License-Identifier: SUL-1.0
"""Checks release-ordered drift detection against explicit suffix sums."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DATES = pd.date_range("2025-01-01", periods=150, unit="ns")


def _data(*values):
    dates = _DATES[: len(values) + 3]
    return pd.DataFrame(
        {
            "unique_id": "load",
            "ds": dates,
            "available_at": dates,
            "signal": [-1.0, 0.0, 1.0, *values],
        }
    )


def _fit(data, **kwargs):
    options = {"as_of": _DATES[3], "min_history": 3, "column": "signal"}
    return forecast.fit_cusum(data, **(options | kwargs))


def _forecast(data):
    return data.assign(
        model="lag",
        horizon=1,
        origin=data.ds,
        actual=data.signal,
        prediction=0.0,
    )


@pytest.mark.parametrize("direction", ["both", "up", "down"])
def test_each_chart_equals_largest_positive_allowance_adjusted_suffix(
    direction,
):
    """Independent nonrecursive calculation, including resets on alerts."""
    rng = np.random.default_rng(736)
    values = rng.integers(-4, 5, size=100) / 2
    data = _data(*values)
    monitor = _fit(data, threshold=3, allowance=0.25, direction=direction)
    scores = monitor.score(data)
    start = 0
    for i, row in enumerate(scores.itertuples()):
        suffix = values[start : i + 1][::-1]
        up = max(0, *(suffix - 0.25).cumsum()) if direction != "down" else 0
        down = max(0, *(-suffix - 0.25).cumsum()) if direction != "up" else 0
        assert (row.cusum_up, row.cusum_down) == (up, down)
        assert row.anomaly_score == max(up, down)
        assert row.is_anomaly == (max(up, down) >= 3)
        if row.is_anomaly:
            start = i + 1
            assert row.direction == ("up" if up > down else "down")
        else:
            assert row.direction == "inside"
            assert pd.isna(row.change_start)
    assert scores.is_anomaly.sum() > 1


def test_small_bias_inside_all_intervals_triggers_shift_warning():
    """One-step forecasts change bias but never cross their bounds."""
    data = pd.DataFrame(
        {
            "ds": _DATES[:30],
            "y": 100 + np.cumsum([0] + [-1, 0, 1] * 7 + [1] * 8),
        }
    )
    result = forecast.run(
        data, {"lag": forecast.seasonal(1)}, horizon=1, windows=29
    )
    chart = forecast.fit_cusum(
        result.backtest, model="lag", as_of=_DATES[22], threshold=3
    )
    assert isinstance(chart, forecast.CusumMonitor)
    rows = result.backtest.query("model == 'lag'").iloc[-8:]
    assert rows.actual.between(rows.lower, rows.upper).all()
    decisions = chart.score(result.backtest)
    assert decisions.n_history.eq(21).all()
    assert decisions.value.eq(1).all()
    np.testing.assert_allclose(decisions.scale, np.sqrt(14 / 20))
    alarm = decisions[decisions.is_anomaly]
    assert alarm.ds.tolist() == [_DATES[26]]
    assert alarm.change_start.tolist() == [_DATES[22]]
    assert alarm.change_available_at.item() == rows.available_at.iloc[0]
    assert decisions.cusum_up.iloc[5] == decisions.cusum_up.iloc[0]
    labels = decisions[["unique_id", "ds"]].assign(
        is_anomaly=decisions.ds.eq(_DATES[26])
    )
    assert forecast.detection_scores(decisions, labels).f1.item() == 1


def test_immutable_batches_late_target_and_tied_publications():
    data = _data(1, 1, 1, 1, -1, -1)
    data.loc[3, "available_at"] = _DATES[6]
    data = data.sample(frac=1, random_state=3)
    # The January 4 target misses calibration. It arrives together with
    # January 7 and follows the earlier publication of January 6.
    chart = _fit(data, as_of=_DATES[5], scale=1, threshold=0.75)
    assert chart.summary().baseline.item() == 0.25
    assert chart.summary().n_history.item() == 4
    later, first = chart.update(data, as_of=_DATES[6])
    assert later.summary().cusum_up.item() == 0.25
    assert chart.summary().cusum_up.item() == 0
    assert first.ds.tolist() == [_DATES[5]]
    batch = data[data.available_at >= _DATES[6]]
    end, last = later.update(batch, as_of=_DATES[9])
    assert last.ds.tolist() == list(_DATES[[3, 6, 7, 8]])
    assert last.is_anomaly.tolist() == [False, True, True, True]
    assert last.change_start.iloc[1] == _DATES[5]
    assert last.available_at.iloc[1] == _DATES[6]
    pd.testing.assert_frame_equal(
        pd.concat([first, last], ignore_index=True), chart.score(data)
    )
    assert end == chart.update(data, as_of=_DATES[9])[0]
    assert end.summary().cusum_down.item() == 0
    assert end.score(data).empty


def test_late_release_can_be_first_evidence_and_future_truth_stays_hidden():
    data = _forecast(_data(1, 0, 1, np.nan))
    data.loc[3, "available_at"] = _DATES[5]
    chart = _fit(data, model="lag", column=None, threshold=1)
    decisions = chart.score(data, as_of=_DATES[6])
    assert decisions.ds.tolist() == list(_DATES[[4, 3, 5]])
    alert = decisions[decisions.is_anomaly]
    assert alert.change_start.item() == _DATES[3]
    assert alert.change_available_at.item() == _DATES[5]
    assert alert.available_at.item() == _DATES[5]
    data.loc[6, "actual"] = 1e20
    pd.testing.assert_frame_equal(decisions, chart.score(data, as_of=_DATES[6]))
    assert chart.score(data).is_anomaly.iloc[-1]


def test_separate_charts_for_each_series_and_lead():
    base = _forecast(_data(1, 1))
    farther = base.assign(
        origin=base.ds - pd.Timedelta(1, "D"),
        horizon=2,
        prediction=[10, 10, 10, 12, 12],
    )
    other = base.assign(unique_id="price", prediction=base.actual * 2)
    data = pd.concat([base, farther, other], ignore_index=True)
    chart = _fit(data, model="lag", column=None, threshold=1)
    assert chart.summary().baseline.tolist() == [0, -10, 0]
    scores = chart.score(data)
    assert scores.direction.tolist() == ["inside"] * 3 + ["up", "down", "down"]
    with pytest.raises(ValueError, match="No fitted reference"):
        chart.score(base.assign(unique_id="new"))
    with pytest.raises(ValueError, match="No fitted reference"):
        chart.score(base.assign(horizon=3))


def test_missing_custom_score_abstains_without_reset():
    data = _forecast(_data(1, np.nan, 1)).assign(actual=-100)
    chart = _fit(data, model="lag", threshold=1)
    decisions = chart.score(data)
    assert decisions.direction.tolist() == ["inside", "inconclusive", "up"]
    assert pd.isna(decisions.is_anomaly.iloc[1])
    assert pd.isna(decisions.anomaly_score.iloc[1])
    assert decisions.change_start.iloc[2] == _DATES[3]
    assert decisions.cusum_up.iloc[2] == 1


def test_constant_history_needs_explicit_scale():
    data = _data(3).assign(signal=[0.1, 0.1, 0.1, 3.1])
    with pytest.raises(ValueError, match="explicit scale"):
        _fit(data)
    chart = _fit(data, scale=1.5)
    assert chart.score(data).standardized.item() == 2
    unchanged = data.assign(signal=0.1)
    precise = _fit(unchanged, scale=1e-20)
    assert precise.score(unchanged).standardized.item() == 0
    with pytest.raises(ValueError, match="min_history"):
        _fit(data.assign(signal=[0, np.nan, 2, 3]))


@pytest.mark.parametrize(
    "options",
    [
        {"threshold": 0},
        {"threshold": np.inf},
        {"threshold": "1"},
        {"allowance": -1},
        {"scale": 0},
        {"scale": True},
        {"scale": np.nan},
        {"min_history": 1},
        {"min_history": False},
        {"direction": "any"},
        {"model": " "},
        {"column": None},
        {"column": 1},
        {"column": "absent"},
        {"as_of": None},
        {"as_of": _DATES[0]},
    ],
)
def test_invalid_settings_fail(options):
    with pytest.raises(ValueError):
        _fit(_data(), **options)


def test_bad_schemas_and_revisions():
    data = _data(1, 1)
    chart = _fit(data)
    with pytest.raises(ValueError, match="later"):
        chart.update(data, as_of=chart.as_of)
    with pytest.raises(ValueError, match="later"):
        chart.score(data, as_of=_DATES[2])
    with pytest.raises(ValueError, match="model"):
        _fit(_forecast(data), model="different")
    with pytest.raises(ValueError, match="model"):
        _fit(_forecast(data))
    with pytest.raises(ValueError, match="Duplicate"):
        chart.score(pd.concat([data, data]))
    with pytest.raises(ValueError, match="Conflicting release"):
        revision = data.iloc[1:2].assign(
            origin=_DATES[0], horizon=2, available_at=_DATES[4]
        )
        data = data.assign(origin=data.ds, horizon=1)
        chart.score(pd.concat([data, revision]))
    with pytest.raises(ValueError, match="unique columns"):
        chart.score(pd.concat([data, data], axis=1))
    with pytest.raises(ValueError, match="available_at"):
        chart.score(data.assign(available_at=data.ds.dt.tz_localize("UTC")))
    with pytest.raises(ValueError, match="precedes"):
        chart.score(data.assign(available_at=data.ds - pd.Timedelta(1, "h")))
    empty = data.iloc[0:0]
    assert chart.update(empty, as_of=_DATES[4])[1].empty
    assert chart.score(empty).dtypes.equals(chart.score(data).dtypes)
    batch = _forecast(data)
    monitor = _fit(batch, model="lag", column=None)
    assert monitor.score(batch.iloc[0:0]).dtypes.equals(
        monitor.score(batch).dtypes
    )


def test_rejects_unrepresentable_values_without_mutating_state():
    data = _data(1e308, 1e308)
    with pytest.raises(ValueError, match="residual"):
        _fit(_forecast(data), model="lag", column=None).score(
            _forecast(data).assign(prediction=-1e308)
        )
    with pytest.raises(ValueError, match="Standardized"):
        _fit(data, scale=0.01).score(data)
    chart = _fit(data, threshold=1.2e308)
    with pytest.raises(ValueError, match="Cumulative"):
        chart.update(data, as_of=_DATES[5])
    assert chart.summary().cusum_up.item() == 0
    with pytest.raises(ValueError, match="Calibration"):
        _fit(_data().assign(signal=[0, 1e308, 1e308]))
    with pytest.raises(ValueError, match="explicit scale"):
        _fit(_data().assign(signal=[0, 1e-300, -1e-300]))


def test_alert_preserves_first_evidence_precision_across_batches():
    data = _data(1, 1)
    date = _DATES[3] + pd.Timedelta(7, unit="ns")
    release = date + pd.Timedelta(9, unit="ns")
    data.loc[3, "ds"] = date
    data.loc[3, "available_at"] = release
    chart = _fit(data, threshold=1)
    later, _ = chart.update(data, as_of=_DATES[4])
    batch = data.iloc[-1:].astype(
        {"ds": "datetime64[s]", "available_at": "datetime64[us]"}
    )
    alerts = later.score(batch)
    assert alerts.change_start.item() == date
    assert alerts.change_available_at.item() == release
