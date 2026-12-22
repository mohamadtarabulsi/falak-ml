# SPDX-License-Identifier: SUL-1.0
"""Check calibration equivalence and forecast reuse across detector types."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import baselines
from falak_ml.forecast import filtering
from falak_ml.forecast import monitor
from falak_ml.forecast import (
    AnomalyScorer,
    fit_anomaly_suite,
)

_DATES = pd.date_range("2026-01-01", periods=30)
_FIT = dict(as_of=_DATES[25], calibration=4, windows=18)
_SPECS = {
    "spike": AnomalyScorer(alpha=0.2),
    "shift": AnomalyScorer(
        method="wasserstein", window=2, alpha=0.2, calibration=5
    ),
    "which": AnomalyScorer(window=3, alpha=0.2, component_wise=True),
}


def _panel():
    data = pd.DataFrame(
        dict(
            unique_id="north",
            ds=_DATES,
            available_at=_DATES + pd.Timedelta(2, "h"),
            y=np.arange(len(_DATES), dtype=float),
        )
    )
    return pd.concat([data, data.assign(unique_id="south", y=-data.y)])


@pytest.mark.parametrize("horizon", [1, 2, 3, 4, 5])
def test_forecast_once_per_origin_and_match_separate_monitors(horizon):
    data = _panel()
    data.loc[(data.ds == _DATES[28]) & (data.unique_id == "north"), "y"] = 92
    calls = []
    model = baselines.seasonal(1)

    def counted(history, future, *, freq):
        calls.append(future.attrs["forecast_origin"])
        return model(history, future, freq=freq)

    options = dict(_FIT, horizon=horizon)
    suite = fit_anomaly_suite(
        data[data.ds < _FIT["as_of"]], _SPECS, model=counted, **options
    )
    assert len(calls) == options["windows"]
    replay = suite.replay(data.sample(frac=1, random_state=1))
    # Context dates start two targets before the first new h-step error.
    # Reuse pre-fit dates from training and forecast any missing ones.
    new = max(25, 25 + horizon - 3)
    assert calls[options["windows"] :] == list(
        _DATES[new + 1 - horizon : len(_DATES) + 1 - horizon]
    )
    assert len(calls) == len(set(calls))
    assert set(replay.scores.scorer) == set(_SPECS)
    for name, spec in _SPECS.items():
        kwargs = {
            k: v for k, v in dataclasses.asdict(spec).items() if v is not None
        }
        single = monitor.fit_anomaly_monitor(
            data, model=model, **{**options, **kwargs}
        )
        expected = single.score(data)
        selected = replay.scores.loc[replay.scores.scorer == name]
        assert selected.window.eq(spec.window).all()
        pd.testing.assert_frame_equal(
            selected[expected.columns].reset_index(drop=True), expected
        )
        pd.testing.assert_frame_equal(replay.residuals, single.residuals(data))


def test_replay_uses_current_publication_for_cached_dates():
    data = _panel()
    late = (data.ds == _DATES[24]) & (data.unique_id == "north")
    data.loc[late, "available_at"] = _DATES[28]
    suite = fit_anomaly_suite(
        data, _SPECS, model=baselines.seasonal(1), horizon=2, **_FIT
    )
    changed = data.copy()
    changed.loc[late, "y"] = 1e7
    before = suite.score(changed, as_of=_DATES[28])
    pd.testing.assert_frame_equal(before, suite.score(data, as_of=_DATES[28]))
    first = before[(before.ds == _DATES[26]) & (before.scorer == "which")]
    assert first.loc[first.unique_id == "north", "is_anomaly"].isna().all()
    assert first.loc[first.unique_id == "south", "is_anomaly"].notna().all()
    after = suite.score(changed, as_of=_DATES[29])
    first = after[(after.ds == _DATES[26]) & (after.scorer == "which")]
    northern = first[first.unique_id == "north"]
    assert northern.available_at.tolist() == [_DATES[28]]
    assert northern.is_anomaly.tolist() == [True]
    changed.loc[data.ds == _DATES[1], "y"] = 42
    with pytest.raises(ValueError, match="History changed"):
        suite.replay(changed)


def test_filter_once_and_withhold_unreleased_residuals():
    data = _panel()
    seen = []

    def masked(values):
        seen.append(values.copy())
        return filtering.moving_average_filter(values, window=5)

    suite = fit_anomaly_suite(
        data, _SPECS, filter_fn=masked, max_history=5, **_FIT
    )
    now = _DATES[25] + pd.Timedelta(2, "h")
    replay = suite.replay(data, as_of=now)
    assert replay.residuals.empty
    assert replay.scores.is_anomaly.isna().all()
    assert len(seen) == _FIT["windows"] + 1
    assert all(block.iloc[-1].isna().all() for block in seen)
    assert len(seen[-1]) == 6
    released = suite.replay(data, as_of=now + pd.Timedelta(1, "ns"))
    assert len(released.residuals) == 2
    assert released.scores.is_anomaly.notna().all()


@pytest.mark.parametrize(
    ("scorers", "message"),
    [
        ([], "mapping"),
        ({}, "mapping"),
        ({" ": AnomalyScorer()}, "names"),
        ({42: AnomalyScorer()}, "names"),
        ({"first": {}}, "AnomalyScorer"),
    ],
)
def test_bad_scorer_configuration(scorers, message):
    with pytest.raises(ValueError, match=message):
        fit_anomaly_suite(
            _panel(), scorers, model=baselines.seasonal(1), **_FIT
        )


def test_reports_which_detector_failed():
    with pytest.raises(ValueError, match="clusters") as failed:
        fit_anomaly_suite(
            _panel(),
            {"shift": AnomalyScorer(method="wasserstein", clusters=2)},
            model=baselines.seasonal(1),
            **_FIT,
        )
    assert failed.value.__notes__ == ["While fitting scorer 'shift'"]


def test_invalid_override():
    with pytest.raises(ValueError, match="calibration"):
        AnomalyScorer(calibration=0)
