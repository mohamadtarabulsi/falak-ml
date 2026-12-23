# SPDX-License-Identifier: SUL-1.0
"""Checks data-only archives for transformed regressions."""

import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import preprocessing

from falak_ml import forecast
from falak_ml.forecast import _pipeline_archive
from falak_ml.forecast import serving_model

_HEADER = struct.Struct("<8sI")


def _sales(ids=("a", "b")):
    parts = []
    for size, key in enumerate(ids, 1):
        time = np.arange(64 + size)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range(end="2025-03-10", periods=time.size),
                    "y": size
                    * (50 + 0.1 * time + 2 * np.sin(time * 2 * np.pi / 7)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _trained(strategy="recursive", estimator=None, **options):
    model = forecast.regression(
        estimator, lags=(1, 7), windows=(3,), strategy=strategy
    )
    recipe = forecast.transform(model, **options)
    return forecast.fit_regression(_sales(), recipe, horizon=3, keep_last_n=7)


def _same(left, right):
    assert left.training_rows == right.training_rows
    assert left.origin == right.origin
    pd.testing.assert_frame_equal(
        left.predict(), right.predict(), check_exact=True
    )


@pytest.mark.parametrize(
    "options",
    [
        {"log1p": True, "scale": True, "differences": (1, 7)},
        {"differences": "auto", "season_length": 7, "scale": "robust"},
        {"differences": "kpss", "season_length": "auto", "max_diffs": 1},
        {"boxcox": True, "differences": (7, 1), "scale": "standard"},
        {"boxcox": True, "scale": "minmax"},
        {"differences": (1,), "scale": "mean_abs"},
        {"global_transformer": preprocessing.StandardScaler(with_mean=False)},
        {"global_transformer": preprocessing.RobustScaler(with_scaling=False)},
        {
            "global_transformer": preprocessing.MinMaxScaler((-2, 2)),
            "differences": (1,),
        },
    ],
)
def test_round_trip_supports_subsets_transfer_and_advancing_state(
    options, tmp_path
):
    path = tmp_path / "sales.falak"
    original = _trained(**options)
    forecast.save_regression(original, path)
    restored = forecast.load_regression(path)
    _same(original, restored)
    _same(original.subset(["a"]), restored.subset(["a"]))
    other = _sales(("north", "south"))
    _same(original.transfer(other), restored.transfer(other))

    observations = original.make_future_dataframe(1).assign(y=[56.5, 112.0])
    restored.update(observations)
    assert original.origin < restored.origin
    original.update(observations)
    _same(original, restored)
    forecast.save_regression(restored, path)
    _same(original, forecast.load_regression(path))


@pytest.mark.parametrize("smallest", [1e-9, 1e-20])
def test_tiny_target_among_the_anchors_needs_no_trust(tmp_path, smallest):
    frame = _sales()
    frame.loc[len(frame) - 2, "y"] = smallest
    recipe = forecast.transform(
        forecast.regression(lags=(1, 7)), boxcox=True, differences=7
    )
    fitted = forecast.fit_regression(frame, recipe, horizon=7)
    path = tmp_path / "tiny"
    forecast.save_regression(fitted, path)
    _same(fitted, forecast.load_regression(path))


def test_anchor_below_every_target_rejected(tmp_path):
    path = tmp_path / "below"
    forecast.save_regression(_trained(boxcox=True, differences=7), path)
    _alter(path, "transform.states.a.anchors", [[-1e6] * 6 + [1]])
    with pytest.raises(ValueError, match="target anchor"):
        forecast.load_regression(path)


def test_tree_forecasts_survive_restore_and_are_served_in_original_units(
    tmp_path,
):
    path = tmp_path / "model"
    fitted = _trained(
        "direct",
        ensemble.RandomForestRegressor(n_estimators=3, random_state=13),
        differences=1,
    )
    forecast.save_regression(fitted, path)
    restored = forecast.load_regression(path)
    expected = fitted.predict()
    pd.testing.assert_frame_equal(expected, restored.predict())
    result = serving_model.Scorer(restored).score_json(b"{}")
    rows = pd.DataFrame(result["predictions"])
    assert "reference" not in rows
    np.testing.assert_allclose(rows.prediction, expected.prediction)


def test_other_archive_consumers_require_plain_regressions(tmp_path):
    path = tmp_path / "model"
    forecast.save_regression(_trained(log1p=True), path)
    with pytest.raises(ValueError, match="recursive boosting"):
        forecast.load_distributed(path)
    body = _HEADER.pack(b"FALAKPIP", 2) + b"{}" + path.read_bytes()
    path.write_bytes(body + hashlib.sha256(body).digest())
    with pytest.raises(ValueError, match="plain regression"):
        _pipeline_archive.load(path)


def test_unsupported_transform_is_rejected_before_overwrite(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"existing")
    fitted = _trained(global_transformer=preprocessing.PowerTransformer())
    with pytest.raises(ValueError, match="Unsupported global"):
        forecast.save_regression(fitted, path, data_only=True)
    assert path.read_bytes() == b"existing"


def _alter(path, field, value):
    raw = path.read_bytes()
    magic, size = _HEADER.unpack_from(raw)
    end = _HEADER.size + size
    data = json.loads(raw[_HEADER.size : end])
    target = data
    *keys, key = field.split(".")
    for part in keys:
        target = target[part]
    target[key] = value
    meta = json.dumps(data).encode("ascii")
    body = _HEADER.pack(magic, len(meta)) + meta + raw[end:-32]
    path.write_bytes(body + hashlib.sha256(body).digest())


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", 2),
        ("version", True),
        ("extra", 0),
        ("states", {}),
        ("states.a.spread", 0),
        ("states.a.spread", True),
        ("states.b.center", 2),
        ("states.a.last", -1),
        ("states.b.last", 10),
        ("states.a.anchors", [[]]),
        ("states.a.anchors", [[1, 2], [1]]),
        ("states.b.anchors", [[1e300] * 7, [1]]),
        ("states.b.anchors", [[-50] * 7, [1]]),
        ("states.a.power", {}),
        ("options.differences", [1] * 257),
        ("options.differences", False),
        ("options.max_diffs", 10000),
        ("options.max_diffs", 1.5),
        ("options.boxcox", True),
        ("global", {"kind": "custom", "values": [[0], [1]]}),
        ("global", {"kind": "standard", "values": [[0], [-1]]}),
    ],
)
def test_invalid_state_rejected_with_new_checksum(tmp_path, field, value):
    path = tmp_path / "bad"
    forecast.save_regression(_trained(log1p=True, differences=(7, 1)), path)
    _alter(path, f"transform.{field}", value)
    with pytest.raises(ValueError, match="Invalid regression archive"):
        forecast.load_regression(path)


@pytest.mark.parametrize("field", ["unit", "exponent"])
def test_invalid_power_rejected(tmp_path, field):
    path = tmp_path / "power"
    forecast.save_regression(_trained(boxcox=True), path)
    _alter(path, f"transform.states.a.power.{field}", -3)
    with pytest.raises(ValueError, match="Box-Cox"):
        forecast.load_regression(path)


def test_versioned_extension_cannot_be_null(tmp_path):
    path = tmp_path / "null"
    forecast.save_regression(_trained(), path)
    _alter(path, "transform", None)
    with pytest.raises(ValueError, match="Invalid target transform"):
        forecast.load_regression(path)


@pytest.mark.parametrize("anchors", [[[1], [1]], [[1, 2], [1, 2]]])
def test_excessive_automatic_orders_rejected(tmp_path, anchors):
    path = tmp_path / "excessive"
    forecast.save_regression(_trained(differences="auto"), path)
    _alter(path, "transform.states.a.anchors", anchors)
    with pytest.raises(ValueError, match="Invalid difference anchors"):
        forecast.load_regression(path)


def test_archive_cannot_skip_a_required_intermediate_lead(tmp_path):
    path = tmp_path / "sparse"
    forecast.save_regression(_trained("direct", differences=1), path)
    _alter(path, "horizon", [1, 3, 4])
    with pytest.raises(ValueError, match="consecutive leads"):
        forecast.load_regression(path)


def test_missing_series_prevents_save(tmp_path):
    fitted = _trained()
    fitted._last.pop("b")  # pylint: disable=protected-access
    with pytest.raises(ValueError, match="Mismatched"):
        forecast.save_regression(fitted, tmp_path / "missing", data_only=True)


@pytest.mark.parametrize(
    "value",
    [
        [],
        [1],
        [2, 1, 3],
        [1, 1, 3],
        [1, 2, 3],
        [0, 3],
        [True, 3],
        [1.0, 3],
        [4],
        "3",
        None,
    ],
)
def test_invalid_sparse_selection_rejected(tmp_path, value):
    path = tmp_path / "bad"
    model = forecast.regression(strategy="direct", lags=(1, 2), windows=(3,))
    fitted = forecast.fit_regression(
        _sales(), forecast.transform(model, differences=1), horizon=[1, 3]
    )
    forecast.save_regression(fitted, path)
    _alter(path, "transform.selected", value)
    with pytest.raises(ValueError, match="Invalid regression archive"):
        forecast.load_regression(path)
