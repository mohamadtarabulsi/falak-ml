# SPDX-License-Identifier: SUL-1.0
"""Exercises per-feature availability, identity and outcome leakage checks."""

import csv
import dataclasses
import datetime
import json
import pathlib

import numpy as np
import pytest

from falak_ml import dataset
from falak_ml import schema
from falak_ml import training
from falak_ml.cv import lookahead

_SIGNAL = schema.Feature("signal", "sensor", "v2", "ratio", -1, 1)
_COUNT = schema.Feature("count", "ledger", "2025.1", "items", 0)
_SPEC = schema.FeatureSchema((_SIGNAL, _COUNT))
_ROW = {
    "decision_time": "2025-01-02T09:00Z",
    "available_at": "2025-01-02T08:59Z",
    "label_end": "2025-01-03T09:00Z",
    "target": "1",
    "count": "0",
    "count__available_at": "2025-01-02T10:59+02:00",
    "count__source": "ledger",
    "count__version": "2025.1",
    "count__unit": "items",
    "signal": "-1",
    "signal__available_at": "2025-01-02T08:57Z",
    "signal__source": "sensor",
    "signal__version": "v2",
    "signal__unit": "ratio",
}


def _csv(directory: pathlib.Path, *rows: dict[str, str]) -> pathlib.Path:
    path = directory / "data.csv"
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_ordered_schema(tmp_path: pathlib.Path) -> None:
    """CSV order can differ from model order, including publication times."""
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(dataclasses.asdict(_SPEC)), encoding="utf-8")
    spec = schema.load(path)
    assert spec == _SPEC
    assert spec.names == ("signal", "count")
    path = _csv(tmp_path, _ROW, dict(_ROW, signal="1"))
    data = dataset.read_csv(path, features=spec.names, schema=spec)
    dataset.validate_schema(data)
    assert data.schema == spec
    assert (
        data.feature_times
        == (
            (
                datetime.datetime(2025, 1, 2, 8, 57, tzinfo=datetime.UTC),
                datetime.datetime(2025, 1, 2, 8, 59, tzinfo=datetime.UTC),
            ),
        )
        * 2
    )
    np.testing.assert_array_equal(data.x, [[-1, 0], [1, 0]])
    for names in (("count", "signal"), ("count",)):
        with pytest.raises(ValueError, match="names and order"):
            dataset.read_csv(path, features=names, schema=spec)


@pytest.mark.parametrize(
    "text",
    [
        "{",
        "[]",
        '{"features": [], "features": []}',
        '{"features": [{"unit": "a", "unit": "b"}]}',
        '{"features": [], "other": 1}',
        '{"features": {}}',
        '{"features": []}',
        '{"features": [null]}',
        '{"features": [{"name": "x"}]}',
    ],
)
def test_reject_ambiguous_schema(tmp_path: pathlib.Path, text: str) -> None:
    """Malformed documents cannot silently disable provenance checks."""
    path = tmp_path / "schema.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        schema.load(path)


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "label_end"},
        {"name": "x__source"},
        {"source": " "},
        {"version": 1},
        {"unit": "percent\nraw"},
        {"unit": " ratio"},
        {"minimum": 2},
        {"maximum": False},
        {"maximum": "1"},
        {"minimum": float("-inf")},
        {"maximum": float("nan")},
        {"maximum": 2**53 + 1},
        {"maximum": 10**500},
        {"max": 1},
    ],
)
def test_invalid_feature(tmp_path: pathlib.Path, fields: dict) -> None:
    """Use explicit identities and finite numeric bounds without coercion."""
    path = tmp_path / "schema.json"
    entry = dataclasses.asdict(_SIGNAL) | fields
    path.write_text(json.dumps({"features": [entry]}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"features\[0\]"):
        schema.load(path)


def test_schema_rejects_duplicate_features() -> None:
    """Two distinct revisions cannot occupy the same feature column."""
    with pytest.raises(ValueError, match="Duplicate feature"):
        schema.FeatureSchema(
            (_SIGNAL, dataclasses.replace(_SIGNAL, version="v3"))
        )


@pytest.mark.parametrize("target", ["target", None])
@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("signal__source", "SENSOR", "signal__source"),
        ("count__version", "2025.10", "count__version"),
        ("signal__unit", "percent", "signal__unit"),
        ("count__source", "", "count__source"),
        ("signal__available_at", "2025-01-02T08:57", "signal__available_at"),
        ("signal", "1.00001", "above maximum"),
        ("count", "-1", "below minimum"),
    ],
)
def test_check_every_row(
    tmp_path: pathlib.Path,
    target: str | None,
    field: str,
    value: str,
    error: str,
) -> None:
    """Training and prediction reject the same drift on the second row."""
    path = _csv(tmp_path, _ROW, _ROW | {field: value})
    with pytest.raises(ValueError, match=f"CSV line 3: .*{error}"):
        dataset.read_csv(
            path, features=_SPEC.names, target=target, schema=_SPEC
        )


@pytest.mark.parametrize(
    ("timestamp", "bound"),
    [
        ("2025-01-02T08:59:00.000001Z", "row available_at"),
        ("2025-01-02T04:00-05:00", "decision_time"),
        ("2025-01-02T09:00:01Z", "decision_time"),
    ],
)
def test_late_input(tmp_path: pathlib.Path, timestamp: str, bound: str) -> None:
    """A valid row timestamp cannot conceal a later feature release."""
    path = _csv(tmp_path, dict(_ROW, count__available_at=timestamp))
    with pytest.raises(
        lookahead.LookaheadError, match=f"count__available_at.*{bound}"
    ):
        dataset.read_csv(path, features=_SPEC.names, schema=_SPEC)


def test_no_partial_schema(tmp_path: pathlib.Path) -> None:
    """Reject missing fields and accidental omission of the schema."""
    row = _ROW.copy()
    del row["count__version"]
    path = _csv(tmp_path, row)
    with pytest.raises(ValueError, match="Missing columns: count__version"):
        dataset.read_csv(path, features=_SPEC.names, schema=_SPEC)
    for names in (_SPEC.names, ("count__source",)):
        with pytest.raises(ValueError, match="metadata requires a schema"):
            dataset.read_csv(path, features=names)
    path = _csv(tmp_path, dict(row, unrelated="3"))
    plain = dataset.read_csv(path, features=("unrelated",))
    assert plain.schema is None and not plain.feature_times


def test_direct_feature_checks(tmp_path: pathlib.Path) -> None:
    """Direct callers get errors for missing, unlabeled or nonfinite input."""
    row = _ROW.copy()
    del row["signal__available_at"]
    with pytest.raises(
        ValueError, match="Missing column: signal__available_at"
    ):
        dataset.feature_time(
            row,
            _SIGNAL,
            decision=dataset.parse_time(row["decision_time"]),
            available=dataset.parse_time(row["available_at"]),
        )
    with pytest.raises(ValueError, match="finite"):
        _SIGNAL.check_value(float("nan"))
    future = dataset.read_csv(
        _csv(tmp_path, _ROW), features=_SPEC.names, schema=_SPEC, target=None
    )
    with pytest.raises(ValueError, match="labeled data"):
        dataset.check_target_leakage(future)


def test_recheck_manual_inputs(tmp_path: pathlib.Path) -> None:
    """Replacing arrays, timestamps or schema cannot bypass fit checks."""
    path = _csv(tmp_path, _ROW)
    data = dataset.read_csv(path, features=_SPEC.names, schema=_SPEC)
    for invalid in (
        dataclasses.replace(data, schema=None),
        dataclasses.replace(data, feature_times=()),
        dataclasses.replace(data, feature_times=((),)),
        dataclasses.replace(data, feature_times=(data.decision_times * 2,)),
        dataclasses.replace(data, x=np.array([[0.5, -1]])),
    ):
        with pytest.raises(ValueError):
            dataset.validate_schema(invalid)


def test_require_fit_schema_at_prediction(tmp_path: pathlib.Path) -> None:
    """A locally valid schema can still disagree with the fitted model."""
    path = _csv(tmp_path, _ROW, dict(_ROW, target="0", signal="0.3"))
    data = dataset.read_csv(path, features=_SPEC.names, schema=_SPEC)
    model = training.refit(data)
    row = dict(_ROW, decision_time="2025-01-04T09:00Z")
    del row["target"], row["label_end"]
    future = dataset.read_csv(
        _csv(tmp_path, row), features=_SPEC.names, schema=_SPEC, target=None
    )
    assert 0 <= model.predict(future)[0] <= 1
    for change in ({"version": "v3"}, {"maximum": 2}, {"unit": "percent"}):
        new_spec = schema.FeatureSchema(
            (dataclasses.replace(_SIGNAL, **change), _COUNT)
        )
        with pytest.raises(ValueError, match="schema must match training"):
            model.predict(dataclasses.replace(future, schema=new_spec))
    with pytest.raises(ValueError, match="schema must match training"):
        model.predict(
            dataclasses.replace(future, schema=None, feature_times=())
        )


@pytest.mark.parametrize(
    ("values", "error"),
    [
        ([1, 0, 1, 0], "exact copy"),
        ([0, 1, 0, 1], "binary complement"),
        ([8, -2.5, 8, -2.5], "exactly encodes"),
    ],
)
def test_outcome_aliases(
    tmp_path: pathlib.Path, values: list[float], error: str
) -> None:
    """Both model entry points reject copied outcomes under unrelated names."""
    path = _csv(
        tmp_path, *(dict(_ROW, target=str(i % 2)) for i in (1, 2, 3, 4))
    )
    data = dataset.read_csv(path, features=_SPEC.names, schema=_SPEC)
    plain = dataclasses.replace(data, schema=None, feature_times=())
    plain.x[:, 1] = values
    for fit in (training.evaluate, training.refit):
        with pytest.raises(ValueError, match=f"count.*{error}"):
            fit(plain)


def test_continuous_targets_and_near_matches(tmp_path: pathlib.Path) -> None:
    """Only exact agreement merits rejection, even for correlated values."""
    path = _csv(tmp_path, _ROW, dict(_ROW, signal="0.5"))
    data = dataset.read_csv(path, features=_SPEC.names, schema=_SPEC)
    with pytest.raises(ValueError, match="signal.*exact copy"):
        training.refit(
            dataclasses.replace(data, y=data.x[:, 0]), task="regression"
        )
    dataset.check_target_leakage(dataclasses.replace(data, y=np.zeros(2)))
    dataset.check_target_leakage(dataclasses.replace(data, y=np.array([0, 1])))
    dataset.check_target_leakage(
        dataclasses.replace(data, y=np.array([-1, 0.5000000000000001]))
    )


@pytest.mark.parametrize(
    "token",
    [
        "1e-400",
        "9007199254740993.0",
        "1000000000000000100.0",
        "0.29999999999999999",
        "0.99999999999999999",
    ],
)
def test_json_bound_must_survive_parsing(
    tmp_path: pathlib.Path, token: str
) -> None:
    """JSON decoding must preserve the stated limit through float conversion."""
    path = tmp_path / "schema.json"
    text = json.dumps({"features": [dataclasses.asdict(_SIGNAL)]})
    path.write_text(
        text.replace('"maximum": 1', f'"maximum": {token}'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="float64"):
        schema.load(path)


@pytest.mark.parametrize(
    ("value", "bound"),
    [
        ("0.29999999999999999", "minimum"),
        ("0.30000000000000001", "maximum"),
    ],
)
def test_csv_bounds_before_rounding(
    tmp_path: pathlib.Path, value: str, bound: str
) -> None:
    """Equal trailing zeros pass, but rounding cannot hide a range violation."""
    feature = dataclasses.replace(_SIGNAL, minimum=0.3, maximum=0.3)
    spec = schema.FeatureSchema((feature,))
    path = _csv(tmp_path, dict(_ROW, signal="0.3000"), dict(_ROW, signal=value))
    with pytest.raises(ValueError, match=f"CSV line 3: .*{bound}"):
        dataset.read_csv(path, features=spec.names, schema=spec)


def test_feature_time_checks_row_availability() -> None:
    """Timely publication of one input cannot certify a late row."""
    decision = dataset.parse_time(_ROW["decision_time"])
    with pytest.raises(
        lookahead.LookaheadError, match="available_at must precede"
    ):
        dataset.feature_time(
            _ROW, _SIGNAL, decision=decision, available=decision
        )


def test_metadata_cannot_be_an_outcome(tmp_path: pathlib.Path) -> None:
    """Even an unselected feature's numeric version is reserved metadata."""
    spec = schema.FeatureSchema((_SIGNAL,))
    with pytest.raises(ValueError, match="metadata column"):
        dataset.read_csv(
            _csv(tmp_path, _ROW),
            features=spec.names,
            schema=spec,
            target="count__version",
        )


def test_direct_api_reserves_metadata_suffixes(tmp_path: pathlib.Path) -> None:
    """Changing a loaded column name cannot make metadata valid model data."""
    data = dataset.read_csv(
        _csv(tmp_path, _ROW), features=_SPEC.names, schema=_SPEC
    )
    with pytest.raises(ValueError, match="metadata column"):
        dataset.validate_schema(dataclasses.replace(data, target="id__source"))
    plain = dataclasses.replace(
        data,
        schema=None,
        feature_times=(),
        features=("count__version", "signal"),
    )
    with pytest.raises(ValueError, match="metadata requires a schema"):
        dataset.validate_schema(plain)


@pytest.mark.parametrize("token", ["0.3000", "1000000000000000128.0", "1e300"])
def test_exact_json_limits(tmp_path: pathlib.Path, token: str) -> None:
    """Preserve exact integer limits and ordinary decimal float spellings."""
    path = tmp_path / "schema.json"
    text = json.dumps({"features": [dataclasses.asdict(_SIGNAL)]})
    path.write_text(
        text.replace('"maximum": 1', f'"maximum": {token}'), encoding="utf-8"
    )
    assert schema.load(path).features[0].maximum == float(token)
