# SPDX-License-Identifier: SUL-1.0
"""Native engine parity, release boundaries and safe booster portability."""

import base64
import json
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import _native
from falak_ml.forecast import _boosted_archive
from falak_ml.forecast import _boosted_trees
from falak_ml.forecast._boosted_schema import Schema
from falak_ml.forecast.boosted_distribution import (
    FittedBooster,
    boosted_joint,
    boosted_quantiles,
    boosted_samples,
)


def _panel(horizon=1, start=0):
    """Splits two series into observed rows and a complete query grid."""
    steps = np.arange(start, start + 50)
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2022-01-01", periods=100)[steps],
            "y": np.sin(steps),
            "promo": steps % 5,
            "price": np.cos(steps) * 5,
        }
    )
    data = pd.concat(
        [frame.assign(unique_id="a"), frame.assign(unique_id="b", y=steps)],
        ignore_index=True,
    )
    future = data.groupby("unique_id").tail(horizon)
    return data.drop(future.index), future.drop(columns="y")


@pytest.mark.parametrize("horizon", [1, 3])
@pytest.mark.parametrize(
    "engine,kind",
    [
        ("catboost", "joint"),
        ("catboost", "quantile"),
        ("catboost", "samples"),
        ("catboost", "gaussian"),
        ("xgboost", "joint"),
        ("xgboost", "quantile"),
        ("xgboost", "samples"),
    ],
)
def test_native_parity_and_reuse(engine, kind, horizon, tmp_path, monkeypatch):
    """Matches native inference without the training engine."""
    pytest.importorskip(engine)
    options = dict(engine=engine, rounds=7, depth=3)
    if kind == "joint":
        recipe = boosted_joint(**options)
    elif kind == "samples":
        recipe = boosted_samples(samples=16, **options)
    else:
        recipe = boosted_quantiles(likelihood=kind, **options)
    history, future = _panel(horizon)
    expected = recipe(history, future, freq="D")
    model = recipe.fit(history, horizon=horizon)
    missing = mock.Mock()
    missing.import_module.side_effect = ImportError("engine missing")
    monkeypatch.setattr(_native, "importlib", missing)
    path = tmp_path / "forecast.json"
    model.save(path)
    restored = FittedBooster.load(path)
    actual = restored.predict(history, future[future.columns[::-1]])
    pd.testing.assert_frame_equal(actual, expected, atol=1e-6, rtol=1e-6)
    history, future = _panel(horizon, start=9)
    pd.testing.assert_frame_equal(
        model.predict(history, future),
        restored.predict(history[history.columns[::-1]], future),
        check_exact=True,
    )
    if kind != "joint":
        pd.testing.assert_frame_equal(
            restored.distribution(history, future).parameters,
            model.distribution(history, future).parameters,
            check_exact=True,
        )
    missing.import_module.assert_not_called()


def _nodes(rows):
    return base64.b64encode(np.asarray(rows, dtype="<f8").tobytes()).decode()


def _fixture(horizon=1, bridge=0):
    """Builds a tiny, deterministic archive independently of engine installs."""
    schema = Schema(
        ("promo", "price"), pd.Timestamp("2022-02-18"), "D", horizon, bridge
    )
    recipe = boosted_joint(rounds=1, depth=1, scale=False)
    data = _boosted_archive.metadata(recipe, schema)
    data["trees"] = [
        {"offset": 0.5, "nodes": _nodes([[-1, index, 0]])}
        for index in range(horizon)
    ]
    return data


def _load(tmp_path, data):
    path = tmp_path / "example.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return FittedBooster.load(path)


def test_publication_bridge_and_schema(tmp_path):
    history, future = _panel(3)
    model = _load(tmp_path, _fixture(3, 1))
    cutoff = future.ds.iloc[1]
    history.attrs["forecast_releases"] = tuple(history.ds)
    future.attrs["forecast_origin"] = cutoff
    result = model.predict(history, future)
    np.testing.assert_array_equal(result.prediction, [0.5, 1.5, 2.5] * 2)
    implicit = future.copy()
    implicit.attrs.clear()
    delayed = history.copy()
    delayed.attrs["forecast_releases"] = tuple(
        delayed.ds + pd.Timedelta(1, "D")
    )
    pd.testing.assert_frame_equal(model.predict(delayed, implicit), result)
    assert not implicit.attrs
    with pytest.raises(ValueError, match="no marginal"):
        model.distribution(history, future)
    with pytest.raises(ValueError, match="covariates"):
        model.predict(history, future.drop(columns="price"))
    future.attrs["forecast_origin"] = future.ds.min()
    with pytest.raises(ValueError, match="bridge"):
        model.predict(history, future)
    future.attrs["forecast_origin"] = cutoff
    future.attrs["forecast_known_at"] = (cutoff,) * len(future)
    with pytest.raises(ValueError, match="precede"):
        model.predict(history, future)
    with pytest.raises(ValueError, match="precedes training"):
        model.predict(
            history.assign(
                ds=[day - pd.Timedelta(4, "D") for day in history.ds]
            ),
            future,
        )


@pytest.mark.parametrize("engine", ["catboost", "xgboost"])
def test_saved_levels_outlast_the_fitting_history(engine, tmp_path):
    """Known series keep their level. A new one uses its own history."""
    pytest.importorskip(engine)
    history, future = _panel(2)
    history["y"] = history["y"] * 10 + 100
    fitted = boosted_quantiles(engine=engine, rounds=9, depth=3).fit(
        history, horizon=2
    )
    fitted.save(tmp_path / "trees.json")
    restored = FittedBooster.load(tmp_path / "trees.json")
    expected = fitted.predict(history, future)
    pd.testing.assert_frame_equal(restored.predict(history, future), expected)
    # Eight days hold every lag but say little about the usual level.
    recent = history.groupby("unique_id").tail(8)
    short = restored.predict(recent, future)
    np.testing.assert_allclose(short.prediction, expected.prediction, 1e-6)
    scaled = history.assign(y=history["y"] * 50 - 7)
    renamed = {"unique_id": {"a": "x", "b": "y"}}
    other = restored.predict(scaled.replace(renamed), future.replace(renamed))
    np.testing.assert_allclose(
        other.prediction, expected.prediction * 50 - 7, 1e-6
    )


def test_older_files_keep_their_raw_targets(tmp_path):
    history, future = _panel()
    data = _fixture()
    del data["settings"]["scale"]
    result = _load(tmp_path, data).predict(history, future)
    np.testing.assert_array_equal(result.prediction, [0.5, 0.5])


@pytest.mark.parametrize(
    "units",
    [
        None,
        [],
        {"ids": ["a"], "center": [0.0]},
        {"ids": ["a"], "center": [0.0], "scale": [0.0]},
        {"ids": ["a"], "center": [0.0], "scale": [np.inf]},
        {"ids": ["a", "a"], "center": [0.0, 0.0], "scale": [1.0, 1.0]},
        {"ids": [None], "center": [0.0], "scale": [1.0]},
        {"ids": ["a"], "center": ["b"], "scale": [1.0]},
    ],
)
def test_scaled_files_need_valid_levels(tmp_path, units):
    data = _fixture()
    data["settings"]["scale"] = True
    with pytest.raises(ValueError, match="Invalid fitted booster"):
        _load(tmp_path, {**data, "units": units})
    good = {"ids": ["a"], "center": [2.0], "scale": [4.0]}
    history, future = _panel()
    model = _load(tmp_path, {**data, "units": good})
    assert model.predict(history, future).prediction.iloc[0] == 0.5 * 4 + 2
    data["settings"]["scale"] = False
    with pytest.raises(ValueError, match="Invalid fitted booster"):
        _load(tmp_path, {**data, "units": good})


def test_no_engine_for_fit(monkeypatch):
    missing = mock.Mock()
    missing.import_module.side_effect = ImportError("engine missing")
    monkeypatch.setattr(_native, "importlib", missing)
    history, _ = _panel()
    with pytest.raises(ImportError):
        boosted_joint().fit(history, horizon=1)


def test_fit_rejects_withheld_or_unsupported_inputs():
    history, future = _panel()
    with pytest.raises(ValueError, match="unique_id"):
        boosted_joint().fit(history.drop(columns="y"), horizon=1)
    history.attrs["forecast_releases"] = tuple([future.ds.min()] * len(history))
    with pytest.raises(ValueError, match="precede"):
        boosted_joint().fit(history, horizon=1)
    history.attrs["forecast_inputs"] = ()
    with pytest.raises(ValueError, match="known"):
        boosted_joint().fit(history, horizon=1)


@pytest.mark.parametrize(
    "changes",
    [
        {"format": "falak-boosted-v2"},
        {"origin": "NaT"},
        {"origin": None},
        {"freq": "0D"},
        {"known": "abc"},
        {"known": ["ds"]},
        {"known": ["price", "price"]},
        {"horizon": 1025},
        {"bridge": True},
        {"extra": "unknown"},
        {"trees": []},
        {"trees": [{"offset": 2.0}]},
        {"trees": [{"offset": np.inf, "nodes": ""}]},
        {"trees": [{"offset": 0.0, "nodes": "bad!"}]},
        {"trees": [{"offset": 0.0, "nodes": _nodes([[-1, 0, 0]] * 4)}]},
        {"trees": [{"offset": 0.0, "nodes": _nodes([[-1, 0, 0]] * 2)}]},
        {"trees": [{"offset": 0.0, "nodes": _nodes([[0, 0, 0]])}]},
    ],
)
def test_invalid_schema_or_tree(tmp_path, changes):
    with pytest.raises(ValueError, match="Invalid fitted booster"):
        _load(tmp_path, {**_fixture(), **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"rounds": 257},
        {"lags": [1000001]},
        {"engine": "external"},
        {"loss_function": "unrecognized"},
        {"calendar": "true"},
    ],
)
def test_invalid_configuration(tmp_path, changes):
    data = _fixture()
    data["settings"].update(changes)
    with pytest.raises(ValueError, match="Invalid fitted booster"):
        _load(tmp_path, data)


def test_limit_and_duplicate_key(tmp_path, monkeypatch):
    path = tmp_path / "invalid.json"
    path.write_bytes(b'{"format":"a","format":"b"}')
    with pytest.raises(ValueError, match="Invalid fitted booster"):
        FittedBooster.load(path)
    model = _load(tmp_path, _fixture())
    monkeypatch.setattr(_boosted_archive, "MAX_BYTES", 1)
    with pytest.raises(ValueError, match="size"):
        model.save(path)
    with pytest.raises(ValueError, match="size"):
        FittedBooster.load(path)


def test_no_short_history_or_nonfinite_forecast(tmp_path):
    history, future = _panel()
    model = _load(tmp_path, _fixture())
    with pytest.raises(ValueError, match="observations"):
        model.predict(history.groupby("unique_id").tail(3), future)
    data = _fixture()
    data["trees"] = [{"offset": 1e308, "nodes": _nodes([[-1, 1e308, 0]])}]
    model = _load(tmp_path, data)
    with pytest.raises(ValueError, match="Nonfinite"):
        model.predict(history, future)


def test_native_export_limits(monkeypatch):
    class Engine:
        """Simulates an unsupported engine transformation."""

        @staticmethod
        def save_model(path, **_):
            payload = {
                "features_info": {"float_features": []},
                "scale_and_bias": [2.0, [1.0]],
            }
            with open(path, "w", encoding="utf-8") as destination:
                json.dump(payload, destination)

    with pytest.raises(ValueError, match="scale"):
        _boosted_trees.convert(Engine(), "catboost", 1, 1)
    monkeypatch.setattr(_boosted_trees, "MAX_BYTES", 1)
    xgb = mock.Mock()
    xgb.get_booster.return_value.save_raw.return_value = b"{}"
    for engine, name in ((Engine(), "catboost"), (xgb, "xgboost")):
        with pytest.raises(ValueError, match="size limit"):
            _boosted_trees.convert(engine, name, 1, 1)
