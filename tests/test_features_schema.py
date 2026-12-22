# SPDX-License-Identifier: SUL-1.0
"""Checks provenance across rolling windows and file boundaries."""

import csv
import dataclasses
import json
import pathlib
import subprocess
import sys

import pytest

from falak_ml import dataset
from falak_ml import features
from falak_ml import schema

_SIGNAL = schema.Feature("signal", "sensor", "v1", "ratio", 0, 10)
_GROUP = schema.Feature("id", "registry", "v2", "code")
_TOTAL = schema.Feature(
    "total", "sum.v1(signal@sensor:v1:ratio,2)", "v1", "ratio", maximum=10
)
_SPEC = schema.FeatureSchema((_SIGNAL, _TOTAL))


def _row(hour, value, **changes):
    """Builds a row with an independently timed input and a quoted payload."""
    return dict(
        {
            "decision_time": f"2025-03-01T{hour:02}:00Z",
            "available_at": f"2025-03-01T{hour-1:02}:50Z",
            "signal": str(value),
            "signal__available_at": "2025-03-01T07:00Z",
            "signal__source": "sensor",
            "signal__version": "v1",
            "signal__unit": "ratio",
            "note": " keep, λ ",
        },
        **changes,
    )


def _write(path, *rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _total(source, output, **settings):
    options = dict(
        name="total",
        column="signal",
        window=2,
        transform=sum,
        formula="sum.v1",
        schema=_SPEC,
    )
    return features.add_rolling_feature(source, output, **(options | settings))


def test_history_contributes_only_the_times_of_used_features(tmp_path):
    """A later publication from an unrelated past column cannot delay total."""
    prior = _row(9, 1, signal__available_at="2025-03-01T09:25+01:00")
    history = _write(tmp_path / "past.csv", prior)
    first = _row(10, 2, available_at="2025-03-01T07:30Z")
    second = _row(11, 3)
    source = _write(tmp_path / "input.csv", first, second)
    output = tmp_path / "output.csv"
    assert _total(source, output, history=history) == 2
    first_time = "2025-03-01T08:25:00+00:00"
    assert _read(output) == [
        dict(
            row,
            available_at=known,
            total=value,
            total__available_at=latest,
            total__source=_TOTAL.source,
            total__version=_TOTAL.version,
            total__unit=_TOTAL.unit,
        )
        for row, value, known, latest in (
            (first, "3.0", first_time, first_time),
            (
                second,
                "5.0",
                "2025-03-01T10:50:00+00:00",
                "2025-03-01T07:00:00+00:00",
            ),
        )
    ]
    data = dataset.read_csv(
        output, features=_SPEC.names, schema=_SPEC, target=None
    )
    assert data.x.tolist() == [[2, 3], [3, 5]]


@pytest.mark.parametrize(
    "change",
    [
        {"signal__version": "v2"},
        {"signal__unit": "percent"},
        {"signal__source": "another"},
        {"signal__available_at": "2025-03-01T08:51Z"},
        {"signal__available_at": "2025-03-01T09:00Z"},
        {"signal__available_at": ""},
        {"signal": "-1"},
    ],
)
@pytest.mark.parametrize("in_history", [False, True])
def test_bad_inputs_abort_even_before_a_complete_window(
    tmp_path, change, in_history
):
    """The same publication and identity checks apply to both files."""
    past = _row(9, 2, **change)
    current = _row(10, 5)
    output = tmp_path / "out.csv"
    path = tmp_path / "input.csv"
    if in_history:
        history = _write(tmp_path / "past.csv", past)
        source = _write(path, current)
    else:
        history = None
        source = _write(path, past, current)
    with pytest.raises(ValueError, match="History" if in_history else "Source"):
        _total(source, output, history=history)
    assert not output.exists()


def test_result_range_violation_rolls_back_earlier_windows(tmp_path):
    """Two valid inputs can still produce an invalid total."""
    path = _write(tmp_path / "in.csv", _row(9, 1), _row(10, 8), _row(11, 8))
    output = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="total.*maximum"):
        _total(path, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "overrides",
    [
        {"formula": None},
        {"formula": "sum.v2"},
        {"formula": ""},
        {"window": 3},
        {"schema": schema.FeatureSchema((_SIGNAL,))},
        {"schema": schema.FeatureSchema((_TOTAL,))},
        {
            "schema": schema.FeatureSchema((_SIGNAL, _GROUP, _TOTAL)),
            "group_by": "id",
        },
        {
            "schema": schema.FeatureSchema(
                (dataclasses.replace(_SIGNAL, unit="percent"), _TOTAL)
            )
        },
    ],
)
def test_incomplete_or_stale_recipe_rejected_before_reading(
    tmp_path, overrides
):
    """The schema must identify the exact formula, inputs and window."""
    with pytest.raises(ValueError):
        _total(tmp_path / "missing.csv", tmp_path / "output.csv", **overrides)


def test_identity_delimiters_cannot_hide_changes():
    """Percent-escaping keeps user text separate from structural punctuation."""
    left = dataclasses.replace(_SIGNAL, source="sensor:a")
    right = dataclasses.replace(_SIGNAL, version="a:v1")
    assert features.rolling_source("sum", left, 2) != features.rolling_source(
        "sum", right, 2
    )


@pytest.mark.parametrize("wrong_version", [False, True])
def test_group_key_is_a_timed_dependency(tmp_path, wrong_version):
    """A late group assignment delays the result and must match the schema."""
    key = dict(
        id="A",
        id__source="registry",
        id__version="v2",
        id__unit="code",
        id__available_at="2025-03-01T08:20Z",
    )
    prior = _row(9, 1, **key)
    current = _row(10, 2, **key)
    current["id__available_at"] = "2025-03-01T08:00Z"
    if wrong_version:
        prior["id__version"] = "v3"
    path = _write(tmp_path / "in.csv", prior, current)
    output = tmp_path / "out.csv"
    source = features.rolling_source("sum.v1", _SIGNAL, 2, _GROUP)
    assert source == "sum.v1(signal@sensor:v1:ratio,2,id@registry:v2:code)"
    total = dataclasses.replace(_TOTAL, source=source)
    spec = schema.FeatureSchema((_SIGNAL, _GROUP, total))
    if wrong_version:
        with pytest.raises(ValueError, match="id__version"):
            _total(path, output, group_by="id", schema=spec)
        assert not output.exists()
    else:
        _total(path, output, group_by="id", schema=spec)
        (row,) = _read(output)
        assert row["total__available_at"] == "2025-03-01T08:20:00+00:00"
        assert row["total__source"] == source


@pytest.mark.parametrize("in_history", [False, True])
def test_plain_mode_cannot_discard_even_partial_metadata(tmp_path, in_history):
    """An isolated version column still signals a provenance-aware CSV."""
    row = _row(9, 2)
    plain = {key: val for key, val in row.items() if "__" not in key}
    partial = dict(plain, signal__version="v1")
    if in_history:
        history = _write(tmp_path / "history.csv", partial)
        current = dict(plain, decision_time="2025-03-01T10:00Z")
    else:
        history = None
        current = partial
    source = _write(tmp_path / "input.csv", current)
    output = tmp_path / "output.csv"
    with pytest.raises(ValueError, match="schema"):
        _total(source, output, schema=None, formula=None, history=history)
    assert not output.exists()


@pytest.mark.parametrize("collision", ["total", *_TOTAL.columns])
def test_existing_result_or_metadata_never_overwritten(tmp_path, collision):
    """Even an orphaned output identity field must be preserved."""
    rows = [_row(hour, 1, **{collision: "keep"}) for hour in (9, 10)]
    path = _write(tmp_path / "in.csv", *rows)
    output = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="exists"):
        _total(path, output)
    assert not output.exists()


def test_cli_uses_one_schema_for_history_source_and_prediction(tmp_path):
    """The signal gap example produces a CSV the strict reader accepts."""
    script = pathlib.Path(__file__).parents[1] / "examples" / "add_feature.py"
    gap = schema.Feature(
        "signal_gap", "signal_gap.v1(signal@sensor:v1:ratio,4)", "v1", "ratio"
    )
    spec = tmp_path / "schema.json"
    spec.write_text(
        json.dumps(
            {"features": [dataclasses.asdict(_SIGNAL), dataclasses.asdict(gap)]}
        ),
        encoding="utf-8",
    )
    past = [_row(9, 1), _row(10, 2), _row(11, 3)]
    history = _write(tmp_path / "history.csv", *past)
    source = _write(tmp_path / "input.csv", _row(12, 8), _row(13, 10))
    output = tmp_path / "out.csv"
    subprocess.run(
        [
            sys.executable,
            script,
            source,
            output,
            "--schema",
            spec,
            "--history",
            history,
        ],
        check=True,
    )
    loaded = schema.load(spec)
    data = dataset.read_csv(
        output, features=loaded.names, schema=loaded, target=None
    )
    assert data.x[:, 1].tolist() == pytest.approx([6, 10 - 13 / 3])


@pytest.mark.parametrize("role", ["column", "name", "target", "group_by"])
def test_metadata_names_are_reserved_in_both_modes(tmp_path, role):
    """Outcome aliases must never become generated provenance columns."""
    with pytest.raises(ValueError, match="metadata"):
        _total(
            tmp_path / "in.csv",
            tmp_path / "out.csv",
            **{role: "total__source"},
        )


def test_incomplete_history_schema_is_rejected(tmp_path):
    """Missing publication times cannot be replaced by the whole row time."""
    past = _row(9, 1)
    del past["signal__available_at"]
    prior = _write(tmp_path / "past.csv", past)
    source = _write(tmp_path / "current.csv", _row(10, 3))
    output = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="signal__available_at"):
        _total(source, output, history=prior)
    assert not output.exists()


def test_history_domain_checked_before_rounding(tmp_path):
    """A historical input outside its range must fail before aggregation."""
    history = _write(tmp_path / "past.csv", _row(9, "0.30000000000000001"))
    source = _write(tmp_path / "in.csv", _row(10, 0.2))
    output = tmp_path / "out.csv"
    signal = dataclasses.replace(_SIGNAL, maximum=0.3)
    spec = schema.FeatureSchema((signal, _TOTAL))
    with pytest.raises(ValueError, match="History line 2: .*maximum"):
        _total(source, output, history=history, schema=spec)
    assert not output.exists()
