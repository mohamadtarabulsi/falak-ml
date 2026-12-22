# SPDX-License-Identifier: SUL-1.0
"""Tests first decisive times and release-safe scoring of event votes."""

import itertools

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DAY = pd.Timestamp("2025-02-01")


def _hours(hours):
    return _DAY + pd.Timedelta(hours=hours)


def _votes():
    return pd.DataFrame(
        {
            "ds": _DAY,
            "unique_id": list("abc"),
            "is_anomaly": [True, False, True],
            "available_at": [_hours(5), _hours(2), _hours(3)],
        }
    )


def _first_decision(values, required, shifts):
    """Replays the vote over possible cutoff times independently."""
    for instant in sorted(set(shifts)):
        visible = [
            value for value, hour in zip(values, shifts) if hour <= instant
        ]
        if visible.count(True) >= required:
            return True, instant
        if visible.count(False) > len(values) - required:
            return False, instant
    return None, None


@pytest.mark.parametrize(
    "vote, required", [("any", 1), ("all", 4), ("majority", 3), (2, 2)]
)
def test_every_combination_of_positive_negative_and_missing(vote, required):
    voters = list("abcd")
    dates = pd.date_range("2025-01-01", periods=3 ** len(voters))
    shifts = [3, 1, 4, 3]
    rows = []
    expected = []
    for date, values in zip(
        dates, itertools.product([True, False, None], repeat=len(voters))
    ):
        decision, time = _first_decision(values, required, shifts)
        expected.append(
            (
                decision,
                pd.NaT if time is None else date + pd.Timedelta(hours=time),
            )
        )
        for uid, value, hour in zip(voters, values, shifts):
            rows.append((date, uid, value, date + pd.Timedelta(hours=hour)))
    data = pd.DataFrame(
        rows, columns=["ds", "unique_id", "is_anomaly", "available_at"]
    )
    result = forecast.aggregate_alerts(
        data.sample(frac=1, random_state=1), series=voters, vote=vote
    )
    assert result.required.eq(required).all()
    assert result.n_series.eq(4).all()
    assert result.unique_id.eq("event").all()
    assert result.ds.tolist() == list(dates)
    flags, releases = zip(*expected)
    pd.testing.assert_series_equal(
        result.is_anomaly, pd.Series(flags, dtype="boolean"), check_names=False
    )
    pd.testing.assert_series_equal(
        result.available_at,
        pd.Series(releases),
        check_names=False,
        check_dtype=False,
    )


def test_absent_series_does_not_reduce_voter_count():
    votes = _votes()
    early = forecast.aggregate_alerts(
        votes, series=list("abc"), as_of=_hours(5)
    )
    assert pd.isna(early.is_anomaly.iat[0])
    assert pd.isna(early.available_at.iat[0])
    at_end = forecast.aggregate_alerts(
        votes, series=list("abc"), as_of=_hours(6)
    )
    assert at_end.is_anomaly.iat[0]
    assert at_end.available_at.iat[0] == _hours(5)
    incomplete = forecast.aggregate_alerts(
        votes, series=list("abcd"), vote="majority"
    )
    assert pd.isna(incomplete.is_anomaly.iat[0])
    veto = forecast.aggregate_alerts(votes, series=list("abcd"), vote="all")
    assert not veto.is_anomaly.iat[0]
    assert veto.available_at.iat[0] == _hours(2)
    assert forecast.aggregate_alerts(
        votes, series=list("abc"), as_of=_DAY
    ).empty


def test_scores_require_decisions_and_independent_labels_before_cutoff():
    votes = _votes().assign(flag_alt=[True, False, False])
    labels = _votes().assign(
        is_anomaly=[False, False, True],
        available_at=[_hours(1), _hours(4), _hours(2)],
    )
    partial = forecast.score_alerts(votes, labels, as_of=_hours(4))
    assert partial.detector.tolist() == ["combined", "alt"]
    assert partial.n.tolist() == [1, 1]
    assert partial.n_unlabeled.tolist() == [1, 1]
    assert partial.n_inconclusive.tolist() == [1, 1]
    assert partial.coverage.tolist() == [0.5, 0.5]
    assert partial.tp.tolist() == [1, 0]
    assert partial.fn.tolist() == [0, 1]
    final = forecast.score_alerts(votes, labels, as_of=_hours(6))
    assert final.fp.tolist() == [1, 1]
    assert final.tn.tolist() == [1, 1]
    assert final.precision.tolist() == [0.5, 0]
    assert final.f1.tolist() == pytest.approx([2 / 3, 0])
    assert forecast.score_alerts(votes, labels, as_of=_DAY).n.sum() == 0


def test_pending_unreadable_votes_or_labels_are_never_used():
    data = _votes().assign(is_anomaly=["pending", True, False])
    events = forecast.aggregate_alerts(
        data, series=list("abc"), vote="any", as_of=_hours(4)
    )
    assert events.is_anomaly.iat[0]
    labels = pd.DataFrame(
        {"ds": [_DAY], "available_at": [_hours(6)], "is_anomaly": ["pending"]}
    )
    metrics = forecast.score_alerts(events, labels, as_of=_hours(6))
    assert metrics.n_unlabeled.iat[0] == 1
    assert np.isnan(metrics.coverage.iat[0])
    with pytest.raises(ValueError, match="boolean"):
        forecast.score_alerts(events, labels, as_of=_hours(7))
    with pytest.raises(ValueError, match="one row"):
        forecast.score_alerts(
            events, pd.concat([labels, labels]), as_of=_hours(6)
        )


@pytest.mark.parametrize(
    "options",
    [
        {"series": []},
        {"series": "abc"},
        {"series": ["a", "b"]},
        {"series": ["a", "a", "b", "c"]},
        {"series": ["a", "b", 1]},
        {"vote": True},
        {"vote": 4},
        {"vote": 0},
        {"vote": "two"},
    ],
)
def test_invalid_voter_set_or_quorum(options):
    with pytest.raises(ValueError):
        forecast.aggregate_alerts(
            _votes(), **({"series": list("abc")} | options)
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda frame: frame.drop(columns="available_at"),
        lambda frame: frame.assign(available_at="pending"),
        lambda frame: frame.assign(available_at=pd.NaT),
        lambda frame: frame.assign(available_at=_hours(-1)),
        lambda frame: frame.assign(available_at=_DAY.tz_localize("UTC")),
        lambda frame: frame.assign(origin=_DAY.tz_localize("UTC")),
        lambda frame: frame.assign(origin=_hours(1)),
        lambda frame: frame.assign(origin=[_DAY, _DAY, _hours(-1)]),
        lambda frame: frame.assign(horizon=[1, 1, 2]),
        lambda frame: frame.assign(horizon=0),
        lambda frame: frame.assign(horizon=1.5),
        lambda frame: frame.assign(is_anomaly=0),
        lambda frame: pd.concat([frame, frame]),
    ],
)
def test_invalid_release_metadata_or_flags(change):
    with pytest.raises(ValueError):
        forecast.aggregate_alerts(change(_votes()), series=list("abc"))
