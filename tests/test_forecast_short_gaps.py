# SPDX-License-Identifier: SUL-1.0
"""Checks that Predictor fills short gaps without scoring the replacements."""

import numpy as np
import pandas as pd
from pandas import testing
import pytest

from falak_ml import forecast

_KEYS = ["unique_id", "ds"]


def _history(periods=80, items=("east", "west")):
    """Weekly sales whose level and trend differ by item."""
    day = np.arange(periods)
    dates = pd.date_range("2025-01-01", periods=periods)
    parts = [
        pd.DataFrame(
            {
                "unique_id": item,
                "ds": dates,
                "y": 50.0 * (index + 1) + day + 9 * np.sin(day * 2 * np.pi / 7),
            }
        )
        for index, item in enumerate(items)
    ]
    return pd.concat(parts, ignore_index=True)


def _models():
    return {
        "ridge": forecast.regression(lags=[1, 7], windows=(), ewm=()),
        "last": forecast.seasonal(1),
    }


def _fit(data, *, calibration_windows=0, windows=3, **options):
    predictor = forecast.Predictor(3, max_gap=3, metric="mae", **options)
    return predictor.fit(
        data,
        _models(),
        windows=windows,
        calibration_windows=calibration_windows,
    )


def _gapped():
    """Absent rows, a blank target and a series that stops two days early."""
    data = _history()
    data.loc[74, "y"] = np.nan
    return data.drop(index=[20, 21, 75, 158, 159])


def test_complete_history_is_unchanged():
    data = _history()
    expected = forecast.Predictor(3, metric="mae").fit(data, _models())
    actual = _fit(data)
    testing.assert_frame_equal(actual.predict(), expected.predict())
    testing.assert_frame_equal(actual.leaderboard(), expected.leaderboard())
    assert actual.filled.empty and expected.filled.empty


def test_repeats_the_last_observation():
    predictor = _fit(_gapped())
    filled = predictor.filled
    dates = filled.groupby("unique_id")["ds"].apply(list).to_dict()
    days = pd.date_range("2025-01-01", periods=80)
    assert dates == {
        "east": [days[20], days[21], days[74], days[75]],
        "west": [days[78], days[79]],
    }
    complete = _history()["y"]
    donors = complete[[19, 19, 73, 73, 157, 157]]
    np.testing.assert_array_equal(filled["y"], donors)
    # A replacement is only known once its own period has ended.
    ends = filled["ds"] + pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
    np.testing.assert_array_equal(filled["available_at"], ends)
    forecasts = predictor.predict()
    assert forecasts["origin"].unique() == [days[-1] + pd.Timedelta(days=1)]


@pytest.mark.parametrize("calibration_windows", [0, 2])
def test_never_scores_a_replacement(calibration_windows):
    """Validation, votes and calibration only see real outcomes."""
    data = _gapped()
    predictor = _fit(data, calibration_windows=calibration_windows, windows=8)
    observed = pd.MultiIndex.from_frame(data.dropna()[_KEYS])
    tables = [predictor.validation_predictions()]
    if calibration_windows:
        tables.append(predictor.calibration_predictions())
    dropped = 0
    for table in tables:
        assert pd.MultiIndex.from_frame(table[_KEYS]).isin(observed).all()
        actual = table.merge(data, on=_KEYS)
        np.testing.assert_array_equal(actual["actual"], actual["y"])
        grid = table["origin"].nunique() * 2 * 3 * table["model"].nunique()
        dropped += grid - len(table)
    assert dropped == 4 * 3


def test_replacements_wait_for_a_late_donor():
    data = _gapped()
    released = data["ds"] + pd.Timedelta(hours=30)
    released = released.clip(upper=pd.Timestamp("2025-03-21 12:00"))
    data["available_at"] = released.where(data["y"].notna())
    filled = _fit(data).filled.set_index(_KEYS)["available_at"]
    # Day 73 arrives at 06:00 on day 74, before the replacement's period ends.
    assert filled["east", pd.Timestamp("2025-03-16")] == pd.Timestamp(
        "2025-03-17"
    ) - pd.Timedelta(1, "ns")
    late = data.copy()
    late.loc[73, "available_at"] = pd.Timestamp("2025-03-19 12:00")
    filled = _fit(late).filled.set_index(_KEYS)["available_at"]
    assert (
        filled["east", pd.Timestamp("2025-03-16")]
        == late.loc[73, "available_at"]
    )


def test_past_weights_and_labels_follow_their_roles():
    data = _history().assign(price=lambda rows: rows["y"] / 2, weight=2.0)
    data["region"] = data["unique_id"]
    data.loc[30, "y"] = np.nan
    data = data.drop(index=40)
    predictor = forecast.Predictor(
        3,
        max_gap=1,
        past=["price"],
        categorical=["region"],
        sample_weight="weight",
    ).fit(data)
    # pylint: disable-next=protected-access
    rows = predictor._state.history.set_index(_KEYS).loc["east"].iloc[[30, 40]]
    # A blank target keeps its own price. An absent row repeats the last one.
    np.testing.assert_array_equal(rows["price"], data["price"][[30, 39]])
    assert rows["weight"].eq(0).all() and rows["region"].eq("east").all()
    without = forecast.Predictor(
        3, max_gap=1, past=["price"], sample_weight="weight"
    ).fit_single(data, forecast.regression(strategy="direct"))
    changed = data.assign(weight=data["weight"].mask(data["y"].isna(), 99))
    other = forecast.Predictor(
        3, max_gap=1, past=["price"], sample_weight="weight"
    ).fit_single(changed, forecast.regression(strategy="direct"))
    testing.assert_frame_equal(without.predict(), other.predict())


def test_known_inputs_must_be_supplied():
    data = _history().assign(promotion=lambda rows: rows.index % 5 == 0)
    data["promotion"] = data["promotion"].astype(float)
    data["known_at"] = pd.Timestamp("2024-12-01")
    data.loc[60, "y"] = np.nan
    predictor = _fit(data, known=["promotion"])
    # pylint: disable-next=protected-access
    history = predictor._state.history
    np.testing.assert_array_equal(history["promotion"], data["promotion"])
    with pytest.raises(ValueError, match="known inputs for east at 2025-03-02"):
        _fit(data.drop(index=60), known=["promotion"])


@pytest.mark.parametrize("calibration_windows", [0, 2])
def test_save_and_update_match_a_single_fit(tmp_path, calibration_windows):
    """Gaps across the update boundary use targets from the old history."""
    data = _gapped()
    cutoff = pd.Timestamp("2025-03-16")
    head = data[data["ds"] < cutoff]
    tail = data[data["ds"] >= cutoff].astype({"ds": str})
    predictor = _fit(head, calibration_windows=calibration_windows)
    predictor.save(tmp_path / "gaps.falak")
    loaded = forecast.Predictor.load(tmp_path / "gaps.falak")
    testing.assert_frame_equal(loaded.predict(), predictor.predict())
    testing.assert_frame_equal(loaded.filled, predictor.filled)

    loaded.update(tail, refit=True)
    direct = _fit(data)
    testing.assert_frame_equal(loaded.filled, direct.filled)
    for name in ("ridge", "last"):
        testing.assert_frame_equal(
            loaded.predict(model=name), direct.predict(model=name)
        )
    with pytest.raises(ValueError, match="Updates must start at 2025-03-22"):
        loaded.update(tail)


def test_daily_updates_accept_a_silent_series():
    data = _history()
    head, tail = (
        data[data["ds"] < "2025-03-19"],
        data[data["ds"] >= "2025-03-19"],
    )
    predictor = _fit(head)
    for _, day in tail[tail["unique_id"] == "east"].groupby("ds"):
        predictor.update(day)
        assert predictor.origin == day["ds"].iloc[0] + pd.Timedelta(days=1)
        if len(predictor.filled) == 3:
            break
    assert predictor.filled["unique_id"].eq("west").all()


def test_replays_a_panel_without_scoring_replacements():
    data = _gapped()
    predictor = _fit(data[data["ds"] < "2025-03-10"])
    rows = predictor.panel_predictions(data, windows=3)
    observed = pd.MultiIndex.from_frame(data.dropna()[_KEYS])
    assert pd.MultiIndex.from_frame(rows[_KEYS]).isin(observed).all()
    assert len(rows) == (3 * 2 * 3 - 4) * 3
    assert len(predictor.predict_panel(data)) == 2 * 3 * 3


def test_transfer_keeps_the_evidence_verifiable(tmp_path):
    """A reload repeats the calibration check without the filled rows."""
    data = _gapped()
    predictor = _fit(data, calibration_windows=6)
    fresh = _history(items=("north",)).drop(index=[70])
    moved = predictor.transfer(fresh, use_source_calibration=True)
    assert moved.filled["ds"].tolist() == [pd.Timestamp("2025-03-12")]
    moved.save(tmp_path / "moved.falak")
    loaded = forecast.Predictor.load(tmp_path / "moved.falak")
    testing.assert_frame_equal(
        loaded.predict_intervals(level=0.8, by=()),
        moved.predict_intervals(level=0.8, by=()),
    )


def test_separate_tuning_data_can_have_gaps():
    data = _gapped()
    cutoff = pd.Timestamp("2025-03-10")
    predictor = forecast.Predictor(3, max_gap=3, metric="mae").fit(
        data[data["ds"] < cutoff],
        _models(),
        tuning_data=data[data["ds"] >= cutoff],
    )
    assert len(predictor.filled) == 6
    keys = pd.MultiIndex.from_frame(predictor.validation_predictions()[_KEYS])
    assert keys.isin(pd.MultiIndex.from_frame(data.dropna()[_KEYS])).all()


def test_quantile_search_requires_complete_history():
    with pytest.raises(ValueError, match="needs complete history"):
        forecast.Predictor(3, max_gap=1).fit_quantiles(_history(), windows=2)


@pytest.mark.parametrize(
    "change,message",
    [
        (
            lambda rows: rows.drop(index=range(30, 34)),
            "east has no targets for 4 periods from 2025-01-31 00:00:00, "
            "more than max_gap=3",
        ),
        (
            lambda rows: rows.iloc[:-4],
            "more than max_gap=3. Pass keep_ended=True",
        ),
        (
            lambda rows: rows.assign(
                y=rows["y"].where(rows["unique_id"] != "west")
            ),
            "west has no observed targets",
        ),
        (
            lambda rows: rows.assign(y=rows["y"].mask(rows.index % 80 == 79)),
            "No series has a target after 2025-03-20",
        ),
        (
            lambda rows: pd.concat([rows, rows.iloc[[5]]]),
            "Duplicate",
        ),
        (
            lambda rows: rows.assign(
                ds=rows["ds"].mask(
                    rows.index == 5, pd.Timestamp("2025-01-06 12:00")
                )
            ),
            "east has a row at 2025-01-06 12:00:00, which is not on freq=D",
        ),
    ],
)
def test_explains_what_it_cannot_fill(change, message):
    with pytest.raises(ValueError) as error:
        _fit(change(_history()))
    assert message in str(error.value)


@pytest.mark.parametrize("max_gap", [-1, 1.5, True, None])
def test_rejects_invalid_limits(max_gap):
    with pytest.raises(ValueError, match="max_gap must be a positive integer"):
        forecast.Predictor(3, max_gap=max_gap)
