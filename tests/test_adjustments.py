# SPDX-License-Identifier: SUL-1.0
"""Tests for logging manual changes and measuring whether they helped."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_START = pd.Timestamp("2024-01-01")


def _issue(values, day=0, periods=1):
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b", "c"][: len(values)], periods),
            "ds": np.tile(
                pd.date_range(_START, periods=day + periods)[day:], len(values)
            ),
            "prediction": np.repeat(np.array(values, dtype=float), periods),
        }
    )


def _new(series, value, day=0, **columns):
    dates = {"ds": [_START + pd.Timedelta(day, "D")]}
    return pd.DataFrame(
        {"unique_id": [series], **dates, "new": [value], **columns}
    )


@pytest.fixture(name="log")
def _log(tmp_path):
    return forecast.AdjustmentLog(tmp_path / "changes.db", replay=True)


def test_keeps_the_original_through_changes_and_restarts(log, tmp_path):
    issued = _issue([10, 20], periods=2).assign(
        lower=lambda rows: rows["prediction"] - 4,
        upper=lambda rows: rows["prediction"] + 4,
        model="ensemble",
    )
    untouched = issued.copy()
    once = log.apply(issued, _new("a", 15), who="Ana", reason="promotion")
    twice = log.apply(once, _new("a", 12, who="Ben", reason="too high"))
    pd.testing.assert_frame_equal(issued, untouched)
    assert once["prediction"].tolist() == [15, 10, 20, 20]
    assert twice["prediction"].tolist() == [12, 10, 20, 20]
    assert twice["original"].tolist() == [10, 10, 20, 20]
    assert twice["adjusted"].tolist() == [True, False, False, False]
    assert twice["lower"].tolist() == [8, 6, 16, 16]
    assert twice["upper"].tolist() == [16, 14, 24, 24]

    # The untouched forecast is enough to get every change back.
    log = forecast.AdjustmentLog(tmp_path / "changes.db", replay=True)
    pd.testing.assert_frame_equal(log.apply(issued), twice)
    log.apply(issued, _new("a", 12), who="Ana", reason="same value")
    rows = log.changes
    assert rows[["original", "old", "new"]].to_numpy().tolist() == [
        [10, 10, 15],
        [10, 15, 12],
    ]
    assert rows["who"].tolist() == ["Ana", "Ben"]
    assert rows["reason"].tolist() == ["promotion", "too high"]
    assert (pd.to_datetime(rows["time"]).diff().dropna().dt.days == 0).all()


def test_report_equals_errors_worked_out_by_hand(log):
    log.apply(_issue([10, 20]), _new("a", 14), who="Ana", reason="promotion")
    log.apply(_issue([10, 20]), _new("a", 11), who="Ben", reason="too high")
    log.apply(
        _issue([10, 20], 1), _new("b", 30, day=1), who="Ana", reason="promotion"
    )
    log.apply(_issue([10], 2), _new("a", 9, day=2), who="Ana", reason="other")
    outcomes = pd.concat(
        [
            _issue([13, 21]).rename(columns={"prediction": "y"}),
            _issue([12, 22], 1).rename(columns={"prediction": "y"}),
        ]
    )
    report = log.report(outcomes)
    table = report.table.set_index(["by", "group"])
    columns = ["changes", "dates", "error_before", "error_after"]
    # The final value of a counts once, against the untouched forecast.
    assert table.loc[("all", "all"), columns].tolist() == [2, 2, 2.5, 5]
    assert table.loc[("person", "Ana"), columns].tolist() == [2, 2, 2.5, 4.5]
    assert table.loc[("person", "Ben"), columns].tolist() == [1, 1, 1, 2]
    assert table.loc[("direction", "down"), "gain"] == -1
    assert table.loc[("size", "over 25%"), "changes"] == 2
    assert table.loc[("size", "10% to 25%"), "changes"] == 1
    assert (table["result"] == "too few dates").all()
    assert report.verdict.startswith("Too few forecast dates to judge.")
    assert "Without an outcome so far: 1." in report.notes
    assert len(report.changes) == 3


def _simulate(log, rng, skill, dates=40):
    """Lets one person see part of the surprise and another one guess."""
    outcomes = []
    for day in range(dates):
        issued = _issue([100, 100, 100], day)
        surprise = rng.normal(0, 10, 3)
        guesses = {
            "Ana": skill * surprise + rng.normal(0, 3, 3),
            "Ben": rng.normal(0, 10, 3),
        }
        for name, guess in guesses.items():
            series = 0 if name == "Ana" else 1
            log.apply(
                issued,
                _new("abc"[series], 100 + guess[series], day=day),
                who=name,
                reason="local news",
            )
        outcomes.append(issued.assign(y=100 + surprise))
    return log.report(pd.concat(outcomes))


def test_finds_who_helps_and_who_hurts(log):
    report = _simulate(log, np.random.default_rng(1), skill=0.9)
    result = report.table.set_index(["by", "group"])["result"]
    assert result["person", "Ana"] == "helped"
    assert result["person", "Ben"] == "hurt"
    assert "Clearly helped: person Ana." in report.notes
    assert "Clearly hurt: person Ben." in str(report)


def test_changes_that_make_no_difference_rarely_look_clear(tmp_path):
    rng, called = np.random.default_rng(2), 0
    for run in range(60):
        log = forecast.AdjustmentLog(tmp_path / f"{run}.db", replay=True)
        issued = _issue([100], periods=40).assign(
            origin=lambda rows: rows["ds"]
        )
        change = rng.normal(0, 10, 40)
        log.apply(
            issued, issued.assign(new=100 + change), who="Ana", reason="guess"
        )
        # The outcome is equally likely on either side of the midpoint.
        middle = 100 + change / 2
        report = log.report(issued.assign(y=middle + rng.normal(0, 5, 40)))
        called += report.table["result"].iat[0] in ("helped", "hurt")
    assert called <= 6


def test_late_changes_do_not_count(tmp_path):
    log = forecast.AdjustmentLog(tmp_path / "changes.db")
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    issued = _issue([10], periods=3).assign(
        ds=pd.date_range(today - pd.Timedelta(1, "D"), periods=3)
    )
    log.apply(
        issued, issued.assign(new=[1, 2, 3]), who="Ana", reason="correction"
    )
    assert log.changes["late"].tolist() == [True, False, False]
    report = log.report(issued.assign(y=2.0))
    assert report.changes["new"].tolist() == [2, 3]
    assert "Left out: 1 made after the period had ended." in report.notes
    monthly = forecast.AdjustmentLog(tmp_path / "monthly.db", freq="MS")
    issued = issued[:1].assign(ds=today.replace(day=1))
    monthly.apply(issued, issued.assign(new=4), who="Ana", reason="correction")
    assert not monthly.changes["late"].any()


def test_refuses_what_it_cannot_explain_later(log, tmp_path):
    issued = _issue([10, 20])
    good = {"who": "Ana", "reason": "promotion"}
    for change, options, message in (
        (_new("a", 11), {"who": "Ana"}, "Say reason for every change"),
        (_new("a", 11), {"reason": "x", "who": " "}, "Say who for every"),
        (_new("z", 11), good, "No forecast to change for z on 2024-01-01"),
        (_new("a", np.nan), good, "No new value for a on 2024-01-01"),
        (_new("a", np.inf), good, "finite numbers in new"),
        (pd.concat([_new("a", 1)] * 2), good, "one new per series and date"),
        (issued, good, "Expected rows with ds and new"),
    ):
        with pytest.raises(ValueError, match=message):
            log.apply(issued, change, **options)
    assert log.changes.empty and log.report(issued.assign(y=1)).table.empty

    strict = forecast.AdjustmentLog(tmp_path / "strict.db", limit=0.2)
    strict.apply(issued, _new("a", 12), **good)
    with pytest.raises(ValueError, match="from 10 to 14, more than the limit"):
        strict.apply(issued, _new("a", 14), **good)
    assert strict.apply(issued)["prediction"].tolist() == [12, 20]
    with pytest.raises(ValueError, match="was 10 when it was adjusted"):
        strict.apply(_issue([10.5, 20]))
    weekly = issued.iloc[[0, 0]].assign(
        ds=pd.date_range(_START, periods=2, freq="7D")
    )
    with pytest.raises(ValueError, match="further apart than freq='D'"):
        log.apply(weekly, _new("a", 12), **good)
    for limit in (0, -1, True, "20%"):
        with pytest.raises(ValueError, match="limit must be a positive share"):
            forecast.AdjustmentLog(tmp_path / "x.db", limit=limit)
    with pytest.raises(ValueError, match="confidence must be at least 0.5"):
        log.report(issued.assign(y=1), confidence=95)


def test_the_file_accepts_no_edits(log, tmp_path):
    log.apply(_issue([10]), _new("a", 11), who="Ana", reason="promotion")
    connection = sqlite3.connect(tmp_path / "changes.db")
    with pytest.raises(sqlite3.IntegrityError, match="An adjustment log only"):
        connection.execute("DELETE FROM adjustments")
    connection.execute("DROP TRIGGER keep_values")
    connection.execute("UPDATE adjustments SET body = replace(body, 'A', 'B')")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="Entry 1 of .* was changed"):
        _ = log.changes
