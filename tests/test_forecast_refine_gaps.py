# SPDX-License-Identifier: SUL-1.0
"""Fine-tunes on panels with late starts, blank targets and absent rows."""

import dataclasses
import json
import re

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _checkpoint_data
from falak_ml.forecast import _refine_heads
from falak_ml.forecast import panel
from falak_ml.forecast import predictor
from falak_ml.forecast import refine
from tests import test_forecast_refine as fixtures

_DAYS = 48
_HORIZON = 3


def _rows(name: str, level: float, first: int = 0) -> pd.DataFrame:
    """Encodes the day in each target, so that a window names its dates."""
    days = np.arange(first, _DAYS)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.Timestamp("2025-01-01") + pd.to_timedelta(days, "D"),
            "y": level + days,
        }
    )


def _panel() -> pd.DataFrame:
    """Has a blank target, an absent row and a series that starts late."""
    gaps = _rows("gaps", 1000)
    gaps.loc[20, "y"] = np.nan
    gaps = gaps.drop(index=30)
    return pd.concat([_rows("full", 0), gaps, _rows("late", 2000, 40)])


@pytest.fixture(name="source")
def _source(tmp_path):
    return getattr(fixtures, "_source")("patchtstfm", tmp_path)


def _spy(monkeypatch) -> list:
    """Collects the contexts and labels that reach the network."""
    load, seen = _refine_heads.load, []

    def spy(*args, **kwargs):
        head = load(*args, **kwargs)

        def loss(x, y):
            seen.append((x, y))
            return head.loss(x, y)

        return dataclasses.replace(head, loss=loss)

    monkeypatch.setattr(_refine_heads, "load", spy)
    return seen


def _record(fit) -> dict:
    return json.loads((fit / "falak_fit.json").read_text(encoding="utf-8"))


def test_only_real_targets(source, tmp_path, monkeypatch) -> None:
    """Every window holds consecutive observed days of a single series."""
    batches = _spy(monkeypatch)
    fit = refine.finetune_patchtstfm(
        _panel(),
        tmp_path / "fit",
        checkpoint=source,
        horizon=_HORIZON,
        context_length=12,
        batch_size=16,
        steps=8,
    )
    assert len(_record(fit)["losses"]) == 8
    seen = [row for pair in batches for row in np.concatenate(pair, axis=1)]
    assert {len(row) - _HORIZON for row in seen} == {12, 5}
    names = [int(row[0] // 1000) for row in seen]
    assert set(names) == {0, 1, 2}
    for name, row in zip(names, seen):
        np.testing.assert_array_equal(np.diff(row), 1)
        if name == 1:
            assert not {1020, 1030} & set(row.tolist())


@pytest.mark.parametrize(
    "extra, options, reason",
    [
        (_rows("z", 0).assign(y=np.nan), {}, "no target"),
        (
            _rows("z", 5000, 44),
            {"origin": pd.Timestamp("2025-02-13", tz="UTC")},
            "no target published before 2025-02-13",
        ),
    ],
)
def test_no_history(source, tmp_path, extra, options, reason) -> None:
    """Leaves out a series without targets, unless all train together."""
    options |= dict(checkpoint=source, horizon=_HORIZON, steps=2)
    alone, both = _rows("full", 0), pd.concat([_rows("full", 0), extra])
    with pytest.warns(UserWarning, match=f"1 of 2 series have {reason} and"):
        fit = refine.finetune_patchtstfm(both, tmp_path / "both", **options)
    record = _record(fit)
    assert record["series"] == 1
    fit = refine.finetune_patchtstfm(alone, tmp_path / "alone", **options)
    assert record["losses"] == _record(fit)["losses"]
    with pytest.raises(ValueError, match="each one before the origin. Remove"):
        options |= dict(checkpoint=None, joint=True)
        refine.finetune_toto(both, tmp_path / "joint", **options)


def test_late_labels() -> None:
    """The first late label of a series that trains ends every history.

    Series d starts on that day. The labels of c are all late, so it does
    not train, and b still does.
    """
    parts = [_rows(k, 0, i) for k, i in zip("abcd", (0, 25, 20, 41))]
    data = pd.concat(parts)
    hours = data.unique_id.map({"a": 48, "b": 24, "c": 1000, "d": 24})
    data["available_at"] = data.ds + pd.to_timedelta(hours, "h")
    plan = _checkpoint_data.prepare(data, freq="D", known=())
    with pytest.warns(UserWarning, match="2 of 4 .* First series: c, d."):
        history, future = plan.window(pd.Timestamp("2025-02-13"), 1)
    assert history.unique_id.value_counts().to_dict() == {"a": 41, "b": 16}
    assert sorted(future.unique_id.unique()) == ["a", "b"]


def test_partly_blank_day(source, tmp_path) -> None:
    """A later row without a target changes nothing for the other series."""
    data = pd.concat([_rows("a", 0), _rows("b", 100)])
    blank = pd.DataFrame(
        {"unique_id": "a", "ds": [pd.Timestamp("2025-02-18")], "y": np.nan}
    )
    options = dict(checkpoint=source, horizon=_HORIZON, steps=2)
    records = [
        _record(refine.finetune_patchtstfm(rows, tmp_path / name, **options))
        for name, rows in (("rows", data), ("more", pd.concat([data, blank])))
    ]
    assert records[0] == records[1]


def test_ended_series(source, tmp_path) -> None:
    """The time after a series ended does not count as a gap."""
    ended = [_rows(name, 100).iloc[:12] for name in "bc"]
    fit = refine.finetune_patchtstfm(
        pd.concat([_rows("a", 0), *ended]),
        tmp_path / "fit",
        checkpoint=source,
        horizon=_HORIZON,
        steps=1,
    )
    assert _record(fit)["series"] == 3


def test_leading_blanks(source, tmp_path) -> None:
    """Blank rows before the first target mean a later start."""
    blank = _rows("late", 100)
    blank.loc[:19, "y"] = np.nan
    options = dict(checkpoint=source, horizon=_HORIZON, steps=2)
    records = [
        _record(
            refine.finetune_patchtstfm(
                pd.concat([_rows("full", 0), rows]), tmp_path / name, **options
            )
        )
        for name, rows in (("blank", blank), ("late", _rows("late", 100, 20)))
    ]
    assert records[0] == records[1]


def test_unusable_series(source, tmp_path) -> None:
    """A series without a complete window changes nothing but a warning."""
    options = dict(checkpoint=source, horizon=_HORIZON, steps=2)
    alone = refine.finetune_patchtstfm(
        _rows("full", 0), tmp_path / "alone", **options
    )
    with pytest.warns(UserWarning, match="1 of 2 series .* First series: new"):
        both = refine.finetune_patchtstfm(
            pd.concat([_rows("full", 0), _rows("new", 5000, _DAYS - 4)]),
            tmp_path / "both",
            **options,
        )
    assert _record(alone)["losses"] == _record(both)["losses"]
    name = "weights/model.safetensors"
    assert (alone / name).read_bytes() == (both / name).read_bytes()


def test_forecast_unequal_starts(source, tmp_path) -> None:
    """Forecasts each history as if the other series were not there."""
    data = pd.concat([_rows("full", 0), _rows("late", 2000, 38)])
    fit = refine.finetune_patchtstfm(
        data, tmp_path / "fit", checkpoint=source, horizon=_HORIZON, steps=1
    )
    model = refine.finetuned_model(fit)

    def forecast(rows):
        plan = panel.prepare(rows, allow_unequal_starts=True)
        return model(*plan.window(plan.next_date, _HORIZON), freq="D")

    expected = [forecast(rows) for _, rows in data.groupby("unique_id")]
    pd.testing.assert_frame_equal(
        forecast(data).sort_values(["unique_id", "ds"], ignore_index=True),
        pd.concat(expected, ignore_index=True),
    )


def test_validation(source, tmp_path) -> None:
    """Skips a held-out window that most series cannot score."""
    parts = [_rows(name, 100 * i) for i, name in enumerate("abc")]
    for part in parts[:2]:
        part.loc[_DAYS - 2, "y"] = np.nan
    fit = refine.finetune_patchtstfm(
        pd.concat(parts),
        tmp_path / "fit",
        checkpoint=source,
        horizon=_HORIZON,
        context_length=8,
        steps=1,
        validation_windows=2,
    )
    selected = _record(fit)["validation"]
    # The blank on February 16 leaves the windows that end the day before.
    assert selected["label_ends"] == [
        "2025-02-12T00:00:00",
        "2025-02-15T00:00:00",
    ]
    assert np.isfinite(selected["losses"]).all()


def test_gap_before_validation(source, tmp_path, monkeypatch) -> None:
    """Scores each held-out window with the days after the last gap.

    One day is not enough, which moves the first window before the gap. The
    late series has no window to train on, but it can score the last one.
    """
    parts = [_rows(name, 100 * i) for i, name in enumerate("ab")]
    for part in parts:
        part.loc[40, "y"] = np.nan
    seen = _spy(monkeypatch)
    with pytest.warns(UserWarning, match="than 5 targets in a row before the"):
        fit = refine.finetune_patchtstfm(
            pd.concat([*parts, _rows("late", 5000, 42)]),
            tmp_path / "fit",
            checkpoint=source,
            horizon=_HORIZON,
            context_length=8,
            steps=1,
            batch_size=2,
            validation_windows=2,
        )
    assert _record(fit)["validation"]["label_starts"] == [
        "2025-02-07T00:00:00",
        "2025-02-15T00:00:00",
    ]
    scored = [(tuple(x.shape), y[0, 0].item()) for x, y in seen[:3]]
    assert scored == [((2, 8), 37), ((1, 3), 5045), ((2, 4), 45)]


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda y: y.where(y % 5 != 0), "The longest context is 1 steps"),
        (lambda y: y.where(y % 3 == 0), "At least half of the periods"),
    ],
)
def test_too_many_gaps(source, tmp_path, change, message) -> None:
    """Says how much complete history is missing."""
    data = _rows("full", 0).assign(y=lambda rows: change(rows.y))
    with pytest.raises(ValueError, match=message):
        refine.finetune_patchtstfm(
            data, tmp_path / "fit", checkpoint=source, horizon=_HORIZON
        )


def _mistyped() -> pd.DataFrame:
    data = pd.concat([_rows("a", 0), _rows("b", 0), _rows("c", 0)])
    wrong = data.unique_id.eq("b") & data.ds.eq("2025-02-17")
    return data.assign(ds=data.ds.mask(wrong, pd.Timestamp("2025-04-17")))


def _staggered() -> pd.DataFrame:
    """Every series has a target each week, and together they fill the days."""
    parts = [_rows(name, 0, i).iloc[::7] for i, name in enumerate("abcdefg")]
    return pd.concat(parts)


@pytest.mark.parametrize(
    "data, gap",
    [
        (_mistyped(), "2025-02-17 (a, c) to 2025-04-17 (b)"),
        (_staggered(), "2025-01-01 (a) to 2025-01-08 (a)"),
    ],
)
def test_wrong_dates(source, tmp_path, data, gap) -> None:
    """Names the longest gap of a calendar that is mostly empty."""
    with pytest.raises(ValueError, match=re.escape(f"gap is from {gap}")):
        refine.finetune_patchtstfm(
            data, tmp_path / "fit", checkpoint=source, horizon=_HORIZON
        )


def test_forecast_with_gaps(source, tmp_path) -> None:
    """A Predictor bridges the gaps that training left out."""
    fit = refine.finetune_patchtstfm(
        _panel(), tmp_path / "fit", checkpoint=source, horizon=3, steps=1
    )
    fitted = predictor.Predictor(horizon=3, max_gap=1).fit_single(
        _panel(), refine.finetuned_model(fit)
    )
    rows = fitted.predict()
    assert rows.unique_id.value_counts().to_dict() == {
        "full": 3,
        "gaps": 3,
        "late": 3,
    }
    assert np.isfinite(rows.prediction).all()
