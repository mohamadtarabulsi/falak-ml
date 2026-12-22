# SPDX-License-Identifier: SUL-1.0
"""Check budget accounting, callbacks and ranking on released outcomes."""

import hashlib
import json

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _budget


def _data(size=16, delay=0):
    dates = pd.date_range("2022-01-01", periods=size)
    return pd.DataFrame(
        {
            "unique_id": "x",
            "ds": dates,
            "y": 2.0,
            "available_at": dates + pd.Timedelta(delay, "D"),
        }
    )


def _constant(median, width=0.0):
    def predict(history, future, *, freq):
        assert freq == "D" and not history.empty
        return pd.concat(
            [
                future[["unique_id", "ds"]].assign(
                    quantile=q, prediction=float(median + step * width)
                )
                for q, step in ((0.1, -1), (0.5, 0), (0.9, 1))
            ],
            ignore_index=True,
        )

    return predict


def test_deadline_uses_only_released_labels(monkeypatch):
    """Each callback sees final standalone scores and immutable progress."""
    monkeypatch.setattr(_budget, "perf_counter", iter([9, 9.5, 10]).__next__)
    events = []

    def record(name, scores, report):
        events.append((name, scores.copy(), report))
        scores.clear()

    result = forecast.auto_quantiles(
        _data(delay=1),
        {"one": _constant(3), "two": _constant(4), "later": _constant(2)},
        horizon=1,
        windows=3,
        time_limit=1,
        on_candidate=record,
        ensemble=False,
    )
    assert result.model_names == ("one", "two")
    assert result.skipped_models == ("later",)
    assert result.search == _budget.SearchReport(3, 2, 1, "time_limit")
    assert [event[2] for event in events] == [
        _budget.SearchReport(3, 1, 0.5, None),
        result.search,
    ]
    for name, scores, _ in events:
        assert scores["n"] == 2
        board = result.leaderboard
        assert scores == board.loc[board.model == name].iloc[0].to_dict()


def test_patience_follows_selected_objective():
    """A more accurate median can have a worse tail distribution."""
    models = {
        "narrow": _constant(3),
        "wide": _constant(2, 100),
        "best": _constant(2),
        "tie": _constant(2),
    }
    options = dict(windows=2, patience=1, ensemble=False)
    predictor = forecast.Predictor(1, metric="mae", direction_penalty=2)
    quantile = predictor.fit_quantiles(_data(), models, **options)
    assert quantile.model_best == "narrow"
    assert quantile.skipped_models == ("best", "tie")
    assert quantile.search.stopped_by == "patience"
    events = []
    point = predictor.fit_quantiles(
        _data(),
        models,
        rank_by="point",
        on_candidate=lambda _, row, __: events.append(row["loss"]),
        **options,
    )
    assert point.model_best == "wide"
    assert events == [3, 0, 0]
    assert point.skipped_models == ("tie",)
    assert point.search.stopped_by == "patience"


def test_patience_uses_series_weights():
    """Macro WQL values small series equally to high volume series."""
    data = pd.concat([_data(), _data().assign(unique_id="big", y=200.0)])

    def constant_by_id(small, big):
        def predict(history, future, *, freq):
            values = _constant(small)(history, future, freq=freq)
            values.loc[values.unique_id == "big", "prediction"] = big
            return values

        return predict

    models = {
        "volume": constant_by_id(4, 200),
        "small": constant_by_id(2, 210),
        "both": constant_by_id(2, 200),
    }
    options = dict(horizon=1, windows=2, patience=1, ensemble=False)
    micro = forecast.auto_quantiles(data, models, **options)
    assert micro.model_best == "volume"
    assert micro.skipped_models == ("both",)
    macro = forecast.auto_quantiles(data, models, average="macro", **options)
    assert macro.model_best == "both"
    assert not macro.skipped_models
    assert macro.search.stopped_by is None


def test_budget_archive_and_failure_accounting(monkeypatch, tmp_path):
    """A failed candidate uses time, never a successful trial or a blend."""
    monkeypatch.setattr(_budget, "perf_counter", iter([2, 2.9, 3]).__next__)
    events = []

    def record(*event):
        events.append(event)

    result = forecast.auto_quantiles(
        _data(),
        {},
        point_models={
            "daily": forecast.seasonal(1),
            "broken": forecast.seasonal(99),
            "weekly": forecast.seasonal(7),
        },
        calibration_windows=9,
        horizon=1,
        windows=2,
        time_limit=1,
        on_candidate=record,
        on_error="skip",
    )
    assert result.skipped_models == ("weekly",)
    assert result.model_names == ("daily",)
    assert result.failed_models().model.tolist() == ["broken"]
    assert events[-1] == (
        "broken",
        None,
        _budget.SearchReport(3, 1, 1, "time_limit"),
    )
    path = tmp_path / "budget.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    assert restored.search == result.search
    assert restored.skipped_models == result.skipped_models
    pd.testing.assert_frame_equal(
        restored.failed_models(), result.failed_models()
    )
    refreshed = restored.refresh(_data(size=18))
    assert refreshed.model_names == ("daily",)
    assert refreshed.search is None
    assert not refreshed.skipped_models
    assert len(events) == 2

    header, body = path.read_bytes().split(b"\n", 1)
    for changes in (
        {"skipped_models": ["daily"]},
        {"skipped_models": ["broken"]},
        {"skipped_models": [""]},
        {"skipped_models": []},
        {"requested": 2},
        {"completed": True},
        {"elapsed": -1},
        {"elapsed": False},
        {"stopped_by": None},
        {"stopped_by": "patience"},
    ):
        payload = json.loads(body[32:])
        search = payload["search"]
        if "skipped_models" in changes:
            search.update(changes)
        else:
            search["report"].update(changes)
        blob = json.dumps(payload).encode()
        path.write_bytes(header + b"\n" + hashlib.sha256(blob).digest() + blob)
        with pytest.raises(ValueError):
            forecast.AutoQuantiles.load(path)


def test_failed_first_attempt_can_exhaust_clock(monkeypatch):
    """An expired budget does not try another recipe to hide a failure."""
    monkeypatch.setattr(_budget, "perf_counter", iter([4, 5]).__next__)
    with pytest.raises(ValueError, match="within the time limit"):
        forecast.auto_quantiles(
            _data(),
            {},
            point_models={
                "broken": forecast.seasonal(100),
                "daily": forecast.seasonal(1),
            },
            calibration_windows=9,
            horizon=1,
            windows=1,
            time_limit=1,
            on_error="skip",
        )


@pytest.mark.parametrize(
    "options",
    [{"time_limit": False}, {"patience": 0}, {"on_candidate": "status"}],
)
def test_invalid_search_options(options):
    """Reject invalid controls before fitting any model."""
    with pytest.raises(ValueError, match=next(iter(options))):
        forecast.auto_quantiles(_data(), horizon=1, windows=1, **options)


def test_callback_only_and_exception_propagation():
    """Monitoring works without a limit and its errors are never swallowed."""
    options = dict(horizon=1, windows=1, on_error="skip")
    models = {"daily": _constant(2)}
    events = []
    result = forecast.auto_quantiles(
        _data(),
        models,
        on_candidate=lambda *event: events.append(event),
        **options,
    )
    assert result.search.completed == 1
    assert result.search.stopped_by is None
    assert not result.skipped_models
    assert events[0][2] == result.search

    def abort(*_args):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        forecast.auto_quantiles(_data(), models, on_candidate=abort, **options)


def test_failure_uses_no_patience_and_blend_uses_no_trial(tmp_path):
    """An unsuccessful fit has no score, and the blend is outside the loop."""
    result = forecast.auto_quantiles(
        _data(28),
        {},
        point_models={
            "one": forecast.seasonal(1),
            "bad": forecast.seasonal(100),
            "two": forecast.seasonal(2),
            "three": forecast.seasonal(3),
        },
        windows=3,
        horizon=1,
        on_error="skip",
        patience=1,
        min_samples=1,
    )
    assert result.search.completed == 2
    assert result.search.stopped_by == "patience"
    assert result.skipped_models == ("three",)
    assert result.model_names == ("one", "two", "quantile_ensemble")
    path = tmp_path / "blend.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    assert restored.search == result.search
    assert restored.model_names == result.model_names
    pd.testing.assert_frame_equal(restored.leaderboard, result.leaderboard)


def test_no_score_for_unreleased_targets():
    """A patience stop cannot count an unobserved validation target."""
    with pytest.raises(ValueError, match="No validation outcomes released"):
        forecast.auto_quantiles(
            _data(delay=1),
            {"one": _constant(1)},
            windows=1,
            horizon=1,
            patience=1,
        )


def test_final_candidate_can_finish_over_deadline(monkeypatch):
    """A soft limit is only a stopping reason when trials remain."""
    clock = iter([3, 3.5, 5])
    monkeypatch.setattr(_budget, "perf_counter", clock.__next__)
    result = forecast.auto_quantiles(
        _data(),
        {"bad": _constant(5), "best": _constant(2)},
        horizon=1,
        windows=1,
        time_limit=1,
        ensemble=False,
    )
    assert result.search == _budget.SearchReport(2, 2, 2, None)
    assert result.model_best == "best"
    assert not result.skipped_models
