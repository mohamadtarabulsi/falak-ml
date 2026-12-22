# SPDX-License-Identifier: SUL-1.0
"""Checks future date planning before training on aligned or staggered data."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.future import future_frame, missing_future
from falak_ml.forecast.staggered import predict_staggered


def _history(key="A", count=40):
    """Returns deterministic labels and a calendar fixed before training."""
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range("2025-01-01", periods=count),
            "y": np.arange(count, dtype=float),
            "promo": np.arange(count) % 2,
            "known_at": "2024-12-01",
        }
    )


def test_staggered_origins_match_predictions():
    """A late release creates a bridge but leaves the target dates alone."""
    history = pd.concat([_history(12), _history(10, 32)])
    delays = history.groupby("unique_id").cumcount(ascending=False).eq(0)
    history["available_at"] = history["ds"] + pd.to_timedelta(
        delays.astype(int), unit="D"
    )
    original = history.copy()
    grid = future_frame(history.sample(frac=1, random_state=7), 2)
    assert grid["unique_id"].tolist() == ["10", "10", "12", "12"]
    assert grid["ds"].dt.day.tolist() == [2, 3, 10, 11]
    plan = grid.assign(promo=0, known_at="2025-02-01")
    assert missing_future(history, plan, horizon=2, known=["promo"]).empty
    result = predict_staggered(history, future=plan, horizon=2, known=["promo"])
    assert result["bridge"].eq(1).all()
    pd.testing.assert_frame_equal(result[grid.columns], grid)
    pd.testing.assert_frame_equal(history, original)
    plan.loc[plan["unique_id"] == "12", "known_at"] = "2025-02-09"
    assert missing_future(history, plan, horizon=2, known=["promo"]).empty
    plan.loc[0, "known_at"] = "2025-02-02"
    with pytest.raises(ValueError, match="strictly before"):
        missing_future(history, plan, horizon=2, known=["promo"])


def test_prepared_panel_and_run():
    """Embedded rows count once even when the requested horizon changes."""
    history = _history()
    plan = future_frame(history, 3).assign(promo=1, known_at="2024-12-01")
    data = pd.concat([history, plan], ignore_index=True)
    panel = forecast.prepare(data, known=["promo"])
    assert missing_future(panel, horizon=2).empty
    assert missing_future(data, horizon=3, known=["promo"]).empty
    assert missing_future(panel, horizon=4)["ds"].item() == pd.Timestamp(
        "2025-02-13"
    )
    result = forecast.run(
        data,
        {"ridge": forecast.regression()},
        horizon=3,
        windows=3,
        known=["promo"],
        select=False,
        ensemble=False,
        level=None,
    )
    grid = future_frame(panel, 3)
    pd.testing.assert_frame_equal(result.future[grid.columns], grid)
    override = plan.iloc[:1]
    pending = missing_future(panel, override, horizon=3)
    pd.testing.assert_frame_equal(pending, grid.iloc[1:].reset_index(drop=True))
    with pytest.raises(ValueError, match="prepared"):
        future_frame(panel, 3, freq="h")
    with pytest.raises(ValueError, match="prepared"):
        future_frame(panel, 3, columns={})


def test_prepared_frequency_and_embedded_release():
    """Checks strict issue times on embedded features at a weekly frequency."""
    data = _history(count=3).assign(
        ds=pd.date_range("2025-01-05", periods=3, freq="W-SUN"),
        y=[1, 2, np.nan],
        known_at=["2024-12-01", "2024-12-01", "2025-01-19"],
    )
    panel = forecast.prepare(data, freq="W-SUN", known=["promo"])
    assert future_frame(panel, 2)["ds"].dt.day.tolist() == [19, 26]
    assert missing_future(panel, horizon=1, known=()).empty
    with pytest.raises(ValueError, match="strictly before"):
        missing_future(panel, horizon=1)


def test_source_names_and_missing_rows(tmp_path):
    """Preserves lexical identifiers and distinguishes zero from a blank."""
    history = tmp_path / "past.csv"
    future = tmp_path / "plan.csv"
    history.write_text(
        "sku,date,sales\nNA,2025-01-01,20\n003,2025-01-01,4\n",
        encoding="utf-8",
    )
    future.write_text(
        "code,day,on_sale,posted\n003,2025-01-02,0,2025-01-01\n"
        "003,2025-01-03,,2025-01-01\nNA,2025-01-02,1,\n",
        encoding="utf-8",
    )
    columns = {"sku": "unique_id", "date": "ds", "sales": "y"}
    names = {
        "code": "unique_id",
        "day": "ds",
        "on_sale": "promo",
        "posted": "known_at",
    }
    grid = future_frame(history, 2, columns=columns)
    assert grid["unique_id"].tolist() == ["003", "003", "NA", "NA"]
    missing = missing_future(
        history,
        future,
        horizon=2,
        known=["promo"],
        columns=columns,
        future_columns=names,
    )
    pd.testing.assert_frame_equal(missing, grid.iloc[1:].reset_index(drop=True))


@pytest.mark.parametrize("missing", [pd.NA, None, np.nan, ""])
def test_incomplete_fields_and_duplicate_index(missing):
    """Audit returns each incomplete key once alongside absent rows."""
    history = _history().drop(columns="unique_id")
    grid = future_frame(history, 5)
    rows = (
        grid.iloc[:4]
        .drop(columns="unique_id")
        .assign(
            promo=[0, missing, 1, missing],
            amount=pd.array([0, 1, pd.NA, 2], dtype="Int64"),
            known_at=["2024-02-01", "2024-01-01", "2024-06-03", missing],
        )
    )
    rows.index = [1, 1, 2, 2]
    original = rows.copy()
    missing_keys = missing_future(
        history, rows, horizon=5, known=["promo", "amount"]
    )
    assert missing_keys.equals(grid.iloc[1:].reset_index(drop=True))
    assert (
        missing_future(history, rows, horizon=5)["ds"].item()
        == grid.iloc[-1]["ds"]
    )
    pd.testing.assert_frame_equal(rows, original)


def test_dst_and_equivalent_instants():
    """Skips a nonexistent local hour and compares releases as UTC instants."""
    history = pd.DataFrame({"ds": ["2025-03-09T01:00:00-05:00"], "y": [1.0]})
    future = pd.DataFrame(
        {
            "ds": ["2025-03-09T03:00:00-04:00"],
            "temp": [15],
            "known_at": ["2025-03-09T01:59:59-05:00"],
        }
    )
    grid = future_frame(history, 1, freq="h")
    assert grid["ds"].item() == pd.Timestamp("2025-03-09 07:00")
    kwargs = {"freq": "h", "horizon": 1, "known": ["temp"]}
    assert missing_future(history, future, **kwargs).empty
    future["known_at"] = "2025-03-09T07:00Z"
    with pytest.raises(ValueError, match="strictly before"):
        missing_future(history, future, **kwargs)


def test_empty_and_sparse():
    """Finds holes in embedded rows and handles empty external input."""
    history = _history()
    grid = future_frame(history, 3)
    full = pd.concat([history, grid.iloc[[2]]])
    assert missing_future(full, horizon=3).equals(grid.iloc[:2])
    assert missing_future(full, pd.DataFrame(), horizon=3).equals(grid)
    assert missing_future(history, horizon=3).equals(grid)
    only_null = grid.assign(promo=None, known_at=pd.NaT)
    assert missing_future(
        history, only_null, horizon=3, known=["promo"]
    ).equals(grid)


@pytest.mark.parametrize(
    ("bad", "pattern"),
    [
        ({"promo": np.inf}, "finite"),
        ({"promo": "nan"}, "finite"),
        ({"known_at": "tomorrow"}, "timestamp"),
        ({"y": 1}, "without y"),
        ({"ds": "2025-02-09"}, "1 day earlier than needed"),
        ({"unique_id": "B"}, "No forecast for series B"),
    ],
)
def test_invalid_separate_future(bad, pattern):
    """Corrupt inputs fail even if the corresponding key is present."""
    history = _history()
    rows = future_frame(history, 1).assign(promo=1, known_at="2024-01-01")
    with pytest.raises(ValueError, match=pattern):
        missing_future(history, rows.assign(**bad), horizon=1, known=["promo"])


def test_invalid_schema_and_overlapping_rows():
    """Rejects ambiguous keys, reserved fields and feature misspellings."""
    history = _history()
    rows = future_frame(history, 1)
    with pytest.raises(ValueError, match="More than one row for A on 2025"):
        missing_future(history, pd.concat([rows, rows]), horizon=1)
    with pytest.raises(ValueError, match="Missing future"):
        missing_future(history, rows, horizon=1, known=["promo"])
    with pytest.raises(ValueError, match="future_columns"):
        missing_future(history, horizon=1, future_columns={})
    for names in (["ds"], ["x_at"], ["x", "x"], [2], [" "]):
        with pytest.raises(ValueError, match="covariate"):
            missing_future(history, rows, horizon=1, known=names)
    with pytest.raises(TypeError, match="sequence"):
        missing_future(history, rows, horizon=1, known="promo")


def test_invalid_history():
    """Never imputes missing history or shifts a forecast into a gap."""
    rows = _history(count=3)
    with pytest.raises(ValueError, match="one observed"):
        future_frame(rows.assign(y=np.nan), 1)
    with pytest.raises(ValueError, match="inside observed"):
        future_frame(rows.assign(y=[1, np.nan, 3]), 1)
    with pytest.raises(ValueError, match="contiguous"):
        future_frame(rows.iloc[[0, 2]], 1)
    with pytest.raises(ValueError, match="Duplicate"):
        future_frame(pd.concat([rows, rows]), 1)
    with pytest.raises(ValueError, match="available_at"):
        future_frame(rows.assign(available_at="2024-01-01"), 1)
    with pytest.raises(ValueError, match="positive"):
        future_frame(rows, True)
