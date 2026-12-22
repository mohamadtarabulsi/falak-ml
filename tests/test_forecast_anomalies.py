# SPDX-License-Identifier: SUL-1.0
"""Check anomaly decisions, publication cutoffs and overlapping horizons."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast


def _rows() -> pd.DataFrame:
    """Two series share a target date without sharing an interval."""
    return pd.DataFrame(
        {
            "model": "lag",
            "unique_id": ["a", "b", "a", "b", "a"],
            "origin": pd.to_datetime(["2025-01-01"] * 2 + ["2025-01-02"] * 3),
            "ds": pd.to_datetime(
                ["2025-01-01"] * 2 + ["2025-01-02"] * 2 + ["2025-01-03"]
            ),
            "horizon": [1, 1, 1, 1, 2],
            "available_at": pd.to_datetime(
                [
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-04",
                    "2025-01-03",
                    "2025-01-05",
                ]
            ),
            "prediction": [1.0, -10.0, 2.0, 4.0, 1.0],
            "actual": [0.0, -7.0, -3.0, 5.0, 8.0],
            "lower": [0.0, -11.0, 1.0, 3.0, np.nan],
            "upper": [2.0, -9.0, 3.0, 5.0, np.nan],
        }
    )


def test_directions_and_boundaries() -> None:
    """Both endpoints count as inside. Missing intervals cannot be scored."""
    source = _rows()
    other = source.assign(model="other", prediction=0.0)
    frame = pd.concat([other, source]).sample(frac=1, random_state=8)
    original = frame.copy()
    found = forecast.anomalies(frame, model="lag")
    pd.testing.assert_frame_equal(frame, original)
    assert found["model"].eq("lag").all()
    assert found["direction"].tolist() == [
        "inside",
        "above",
        "below",
        "inside",
        "inconclusive",
    ]
    assert found["distance"].iloc[:4].tolist() == [0, 2, 4, 0]
    assert found["is_anomaly"].iloc[:4].tolist() == [False, True, True, False]
    assert pd.isna(found.iloc[-1]["distance"])
    assert pd.isna(found.iloc[-1]["is_anomaly"])


def test_cutoff_excludes_unpublished_observations() -> None:
    """Even outcomes released at the exact cutoff are still unavailable."""
    rows = _rows()
    cutoff = pd.Timestamp("2025-01-04")
    expected = forecast.anomalies(rows, model="lag", as_of=cutoff)
    assert expected["actual"].tolist() == [0.0, -7.0, 5.0]
    rows.loc[rows["available_at"] >= cutoff, "actual"] = 99.0
    found = forecast.anomalies(rows, model="lag", as_of="2025-01-04")
    pd.testing.assert_frame_equal(expected, found)
    early = forecast.anomalies(rows, model="lag", as_of="2025-01-02")
    assert early.empty
    assert early.columns.equals(expected.columns)


def test_latest_origin_does_not_fall_back() -> None:
    """An older interval cannot substitute for missing recent bounds."""
    rows = _rows().iloc[[-1, -1]].reset_index(drop=True)
    rows.loc[1, "origin"] = pd.Timestamp("2025-01-01")
    rows.loc[1, "horizon"] = 3
    rows.loc[1, ["lower", "upper"]] = [0.0, 2.0]
    found = forecast.anomalies(rows, model="lag")
    assert len(found) == 1
    assert found.iloc[0]["horizon"] == 2
    assert found.iloc[0]["direction"] == "inconclusive"
    assert found["is_anomaly"].isna().all()
    rows.loc[1, "upper"] = -1.0
    with pytest.raises(ValueError, match="bound"):
        forecast.anomalies(rows, model="lag")


def test_real_calibrated_intervals() -> None:
    """A final jump falls above a constant series' calibrated interval."""
    series = pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=30), "y": [10] * 29 + [25]}
    )
    past = forecast.backtest(
        series, {"lag": forecast.seasonal(1)}, horizon=3, windows=15, step=1
    )
    found = forecast.anomalies(past, model="lag")
    assert len(found) == 17
    assert found["is_anomaly"].isna().sum() == 9
    alerts = found[found["is_anomaly"]]
    assert alerts["direction"].tolist() == ["above"]
    assert alerts["distance"].tolist() == [15.0]
    assert alerts["ds"].tolist() == [pd.Timestamp("2025-01-30")]


def test_no_intervals() -> None:
    """A run without interval calibration has no evaluated outcomes."""
    rows = _rows().drop(columns=["lower", "upper"])
    found = forecast.anomalies(rows, model="lag")
    assert found["is_anomaly"].isna().all()
    assert found["distance"].isna().all()
    assert found["direction"].eq("inconclusive").all()


@pytest.mark.parametrize("cutoff", [pd.NaT, "invalid", "2025-03-03T00:00Z", 2])
def test_invalid_cutoff(cutoff: object) -> None:
    """Reject ambiguous cutoffs, missing dates and timezone conversions."""
    with pytest.raises(ValueError, match="as_of"):
        forecast.anomalies(_rows(), model="lag", as_of=cutoff)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("actual", np.inf),
        ("lower", np.nan),
        ("upper", -1),
        ("prediction", np.inf),
        ("n_calibration", 0),
        ("n_calibration", -1),
        ("direction", "inside"),
        ("distance", 0),
        ("is_anomaly", False),
    ],
)
def test_invalid_inputs(column: str, value: object) -> None:
    """Reject invalid numbers, unusable bounds and output collisions."""
    with pytest.raises(ValueError):
        forecast.anomalies(_rows().assign(**{column: value}), model="lag")


def test_required_inputs() -> None:
    """Require a known model and paired endpoint columns."""
    with pytest.raises(ValueError, match="model"):
        forecast.anomalies(_rows(), model="missing")
    with pytest.raises(ValueError, match="lower and upper"):
        forecast.anomalies(_rows().drop(columns="lower"), model="lag")


@pytest.mark.parametrize(
    "changes",
    [
        {"actual": 20.0},
        {"available_at": pd.Timestamp("2025-01-06")},
        {"origin": pd.Timestamp("2025-01-02")},
    ],
)
def test_ambiguous_overlaps(changes: dict) -> None:
    """One target must have one actual, release and forecast per origin."""
    rows = _rows().iloc[[-1, -1]].reset_index(drop=True)
    rows.loc[1, "origin"] = pd.Timestamp("2025-01-01")
    rows.loc[1, "horizon"] = 3
    for name, value in changes.items():
        rows.loc[1, name] = value
    with pytest.raises(ValueError, match="target"):
        forecast.anomalies(rows, model="lag")


def test_distance_overflow() -> None:
    """A distance that exceeds float64 raises rather than reporting infinity."""
    rows = _rows().assign(
        lower=-1e308, upper=-1e308, prediction=-1e308, actual=1e308
    )
    with pytest.raises(ValueError, match="distance"):
        forecast.anomalies(rows, model="lag")


def _errors() -> pd.DataFrame:
    """Returns one-step forecasts with distinct signed errors and no bounds."""
    dates = pd.date_range("2025-01-01", periods=7)
    return pd.DataFrame(
        {
            "model": "lag",
            "unique_id": "a",
            "origin": dates,
            "ds": dates,
            "available_at": dates,
            "horizon": 1,
            "prediction": 2.0,
            "actual": [2.0, 2.25, 2.75, 3.0, 2.5, 0.0, 6.0],
        }
    )


def test_forest_against_independent_fit() -> None:
    """The first eligible observation is never used to fit its detector."""
    rows = _errors()
    original = rows.copy()
    found = forecast.anomalies(
        rows,
        model="lag",
        method="isolation_forest",
        min_history=5,
        contamination=0.2,
    )
    pd.testing.assert_frame_equal(rows, original)
    assert found["n_history"].tolist() == list(range(7))
    assert found["is_anomaly"].iloc[:5].isna().all()
    forest = ensemble.IsolationForest(contamination=0.2, random_state=0)
    forest.fit([[0.0], [0.25], [0.75], [1.0], [0.5]])
    row = found.iloc[5]
    assert row["residual"] == -2.0
    assert row["anomaly_score"] == pytest.approx(
        -forest.score_samples([[-2]])[0]
    )
    assert row["threshold"] == pytest.approx(-forest.offset_)
    assert row["is_anomaly"] == (forest.predict([[-2]])[0] == -1)


def test_forest_uses_only_earlier_releases() -> None:
    """Exclude delayed outcomes and releases exactly at an origin."""
    rows = _errors()
    rows.loc[0, "available_at"] = rows.loc[5, "origin"]
    rows.loc[1, "available_at"] = pd.Timestamp("2025-01-09")
    options = dict(model="lag", method="isolation_forest", min_history=3)
    found = forecast.anomalies(rows, **options)
    assert found["n_history"].tolist() == [0, 0, 0, 1, 2, 3, 5]
    cutoff = forecast.anomalies(rows, as_of="2025-01-07", **options)
    assert cutoff["ds"].tolist() == rows.loc[[0, 2, 3, 4, 5], "ds"].tolist()
    assert forecast.anomalies(rows, as_of="2025-01-01", **options).empty
    rows.loc[[0, 1, 6], "actual"] = 999.0
    changed = forecast.anomalies(rows, **options)
    pd.testing.assert_series_equal(found.iloc[5], changed.iloc[5])
    rows.loc[5, "actual"] = -1e100
    shifted = forecast.anomalies(rows, **options)
    assert found.loc[5, "threshold"] == shifted.loc[5, "threshold"]


def test_forest_overlaps_use_matching_series_and_horizon() -> None:
    """Previously superseded forecasts count only at their own lead."""
    rows = _errors()
    longer = rows.assign(
        horizon=2, origin=pd.date_range("2024-12-31", periods=len(rows))
    )
    other = rows.assign(unique_id="b", actual=40.0)
    frame = pd.concat([rows.iloc[:-1], longer, other.iloc[:3]])
    found = forecast.anomalies(
        frame.sample(frac=1, random_state=0),
        model="lag",
        method="isolation_forest",
    )
    series = found[found["unique_id"] == "a"]
    assert series["horizon"].tolist() == [1] * 6 + [2]
    assert series["n_history"].tolist() == [0, 1, 2, 3, 4, 5, 5]
    assert found.loc[found["unique_id"] == "b", "n_history"].tolist() == [
        0,
        1,
        2,
    ]


def test_forest_on_real_backtest() -> None:
    """The default forest distinguishes the final spike after warmup."""
    rng = np.random.default_rng(0)
    series = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=40),
            "y": np.r_[rng.normal(size=39).cumsum(), 50.0],
        }
    )
    past = forecast.backtest(
        series, {"lag": forecast.seasonal(1)}, horizon=1, windows=24
    )
    found = forecast.anomalies(past, model="lag", method="isolation_forest")
    assert found["is_anomaly"].iloc[:20].isna().all()
    assert found["is_anomaly"].iloc[20:].tolist() == [False, False, False, True]


def test_constant_history_is_inconclusive() -> None:
    """A forest cannot distinguish departures from identical training data."""
    rows = _errors().assign(prediction=0.0, actual=0.0)
    rows.loc[6, "actual"] = 100.0
    found = forecast.anomalies(
        rows, model="lag", method="isolation_forest", min_history=2
    )
    assert (
        found[["is_anomaly", "threshold", "anomaly_score"]].isna().all().all()
    )


@pytest.mark.parametrize(
    "options",
    [
        {"min_history": 1},
        {"min_history": True},
        {"min_history": 3.5},
        {"contamination": np.nan},
        {"contamination": 0.0},
        {"contamination": 0.51},
        {"contamination": True},
    ],
)
def test_invalid_forest_options(options: dict) -> None:
    """Reject invalid settings before warmup."""
    with pytest.raises(ValueError):
        forecast.anomalies(
            _errors(), model="lag", method="isolation_forest", **options
        )


def test_invalid_methods_and_data() -> None:
    """Catch silent method mistakes, clobbered columns and overflow."""
    rows = _errors()
    with pytest.raises(ValueError, match="method"):
        forecast.anomalies(rows, model="lag", method="unknown")
    with pytest.raises(ValueError, match="isolation_forest"):
        forecast.anomalies(rows, model="lag", min_history=10)
    with pytest.raises(ValueError, match="Output"):
        forecast.anomalies(
            rows.assign(threshold=1.0), model="lag", method="isolation_forest"
        )
    with pytest.raises(ValueError, match="Residual"):
        forecast.anomalies(
            rows.assign(actual=1e308, prediction=-1e308),
            model="lag",
            method="isolation_forest",
        )
