# SPDX-License-Identifier: SUL-1.0
"""Archive checks for rolling quantile forecasts and selection evidence."""

import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")
_HEADER = struct.Struct("<9sI")


def _model(lag):
    return forecast.regression(lags=(lag,), windows=(), ewm=())


@pytest.fixture(scope="module", name="saved_selection")
def _saved_selection(tmp_path_factory):
    """Runs one weighted, irregular search with both group and pooled errors."""
    dates = pd.date_range("2026-01-01", periods=36)
    history = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": dates,
                    "y": np.arange(len(dates)) + key,
                    "available_at": dates,
                }
            )
            for key in range(1, 5)
        ],
        ignore_index=True,
    )
    comparison = forecast.select_quantiles(
        history,
        {"recent": _model(1), "earlier": _model(2)},
        horizon=2,
        quantiles=(0.75, 0.5, 0.25),
        horizon_weight=(2, 1),
        cutoffs=dates[[20, 22, 25]],
        warmup_windows=1,
        calibration_windows=1,
        calibration={1: "large", 2: "large", 3: "large", 4: "small"},
        average="macro",
    )
    path = tmp_path_factory.mktemp("quantiles") / "search.falak"
    comparison.save(str(path))
    return comparison, path


def _assert_equivalent(old, new):
    assert old.selected_model == new.selected_model
    pd.testing.assert_frame_equal(old.leaderboard, new.leaderboard)
    pd.testing.assert_frame_equal(old.validation, new.validation)
    pd.testing.assert_frame_equal(
        old.predictor.calibration_predictions(),
        new.predictor.calibration_predictions(),
    )
    pd.testing.assert_frame_equal(
        old.predictor.predict(), new.predictor.predict()
    )
    pd.testing.assert_frame_equal(
        old.predict_quantiles(), new.predict_quantiles()
    )


def test_load_update_and_save_again(saved_selection, tmp_path):
    """Preserves both forecast methods and the grouping rule after updates."""
    expected, path = saved_selection
    restored = forecast.QuantileSelection.load(path)
    _assert_equivalent(expected, restored)
    future = restored.predict_quantiles()
    assert set(future["calibration_scope"]) == {"group", "pooled"}
    assert set(future["n_calibration"]) == {3, 4}
    restored.predictor.update(
        pd.DataFrame(
            {
                "unique_id": [1, 2, 3, 4],
                "ds": pd.Timestamp("2026-02-06"),
                "y": [6, 7, 8, 9],
            }
        )
    )
    assert restored.predict_quantiles()["ds"].min() > future["ds"].min()
    updated = tmp_path / "updated.falak"
    restored.save(updated)
    _assert_equivalent(restored, forecast.QuantileSelection.load(str(updated)))


@pytest.mark.parametrize("groups", ["pooled", "series"])
def test_undefined_normalized_loss_and_delayed_releases(tmp_path, groups):
    """Replays training bridges, a release gap and an undefined WQL."""
    dates = pd.date_range("2025-06-01", periods=30)
    data = pd.DataFrame({"ds": dates, "y": 0.0, "available_at": dates})
    data.loc[15, "available_at"] = dates[16]
    result = forecast.select_quantiles(
        data,
        {"fit": _model(1)},
        horizon=1,
        quantiles=(0.5,),
        calibration=groups,
        fallback="error",
        warmup_windows=1,
        calibration_windows=1,
        cutoffs=dates[[10, 16]],
    )
    path = tmp_path / "single.falak"
    result.save(path)
    loaded = forecast.QuantileSelection.load(path)
    _assert_equivalent(result, loaded)
    assert loaded.leaderboard["wql"].isna().all()
    assert loaded.validation["bridge"].eq(1).all()
    assert loaded.predict_quantiles()["calibration_scope"].eq(groups).all()


@pytest.mark.parametrize(
    "table,column,error",
    [
        ("leaderboard", "pinball", "Score disagrees"),
        ("validation", "prediction", "Modified quantile validation"),
    ],
)
def test_modified_result_does_not_replace_file(
    saved_selection, tmp_path, table, column, error
):
    """Rejects edits to a public result frame before opening the destination."""
    _, path = saved_selection
    restored = forecast.QuantileSelection.load(path)
    getattr(restored, table).at[0, column] += 1
    destination = tmp_path / "keep"
    destination.write_bytes(b"original")
    with pytest.raises(ValueError, match=error):
        restored.save(destination, data_only=True)
    assert destination.read_bytes() == b"original"


def _parts(path):
    payload = path.read_bytes()
    magic, size = _HEADER.unpack_from(payload)
    start = _HEADER.size
    stop = start + size
    return magic, json.loads(payload[start:stop]), payload[stop:-32]


def _pack(magic, document, predictor):
    metadata = json.dumps(document).encode("utf-8")
    body = _HEADER.pack(magic, len(metadata)) + metadata + predictor
    return body + hashlib.sha256(body).digest()


def _reject(path, payload, error="Invalid quantile selection archive"):
    path.write_bytes(payload)
    with pytest.raises(ValueError, match=error):
        forecast.QuantileSelection.load(path)


def test_reject_unrecognized_truncated_and_corrupt_files(
    saved_selection, tmp_path
):
    """Checks both framing and integrity before reading nested data."""
    _, path = saved_selection
    magic, document, predictor = _parts(path)
    payload = path.read_bytes()
    destination = tmp_path / "broken"
    for invalid in (
        b"",
        predictor,
        payload[:-100],
        payload + b"junk",
        _HEADER.pack(magic, 65 << 20),
        _pack(b"FALAK-QS\x00", document, predictor),
        _pack(magic, document, b"broken"),
        _pack(magic, document, b""),
    ):
        _reject(destination, invalid)


@pytest.mark.parametrize(
    "key,value",
    [
        ("extra", "unexpected field"),
        ("levels", None),
        ("levels", [0.5, float("nan")]),
        ("groups", {"1": "wrong"}),
        ("average", "bad"),
        ("fallback", "bad"),
        ("winner", "missing"),
        ("windows", 3),
        ("windows", 100_000_000),
        ("scores", []),
        ("scores", [[], []]),
        ("rows", [[]]),
    ],
)
def test_reject_invalid_metadata(saved_selection, tmp_path, key, value):
    """Recomputes the checksum so malformed fields reach schema validation."""
    _, path = saved_selection
    magic, document, predictor = _parts(path)
    document[key] = value
    _reject(tmp_path / "broken", _pack(magic, document, predictor))


@pytest.mark.parametrize(
    "index,value,error",
    [
        (0, 1, "Expected unique_id strings"),
        (1, "2020-01-02T00:00:00", "Unknown forecast ds"),
        (2, "NaT", "Invalid origin timestamps"),
        (2, "2026-01-21T00:00:00Z", "Invalid origin timestamps"),
        (3, True, "Invalid integer forecast fields"),
        (3, 3, "Incomplete or duplicate"),
        (4, "0", "Invalid numeric reference"),
        (7, "2026-01-21T00:00:00", "Invalid training release cutoff"),
        (8, 1, "n_train disagrees"),
        (10, 1.0, "actual disagrees"),
        (11, "2026-02-04T00:00:00", "Invalid warmup or calibration split"),
    ],
)
def test_reject_invalid_history(saved_selection, tmp_path, index, value, error):
    """Even consistent edits to all recipes must agree with released history."""
    _, path = saved_selection
    magic, document, predictor = _parts(path)
    first = document["rows"][0][:4]
    for row in document["rows"]:
        if row[:4] == first:
            row[index] = value
    _reject(tmp_path / "broken", _pack(magic, document, predictor), error)


def test_reject_mismatched_winner_or_unpaired_evidence(
    saved_selection, tmp_path
):
    """Cross-checks scored rows against the separately saved Predictor."""
    _, path = saved_selection
    magic, document, predictor = _parts(path)
    rows = document["rows"]
    last = max(row[2] for row in rows)
    row = next(
        row for row in rows if row[2] == last and row[9] == document["winner"]
    )
    row[5] += 1
    destination = tmp_path / "broken"
    _reject(
        destination,
        _pack(magic, document, predictor),
        "Predictor validation disagrees",
    )
    row[10] += 1
    _reject(
        destination,
        _pack(magic, document, predictor),
        "Unpaired candidate forecasts",
    )
    rows.pop()
    _reject(
        destination,
        _pack(magic, document, predictor),
        "Unequal candidate forecast counts",
    )


def test_metadata_limit(saved_selection, tmp_path, monkeypatch):
    """Rejects oversized metadata on save as well as load."""
    result, _ = saved_selection
    monkeypatch.setattr(
        "falak_ml.forecast._quantile_selection_io._MAX_METADATA", 1
    )
    with pytest.raises(ValueError, match="exceeds"):
        result.save(tmp_path / "too-large", data_only=True)
