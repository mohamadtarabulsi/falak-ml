# SPDX-License-Identifier: SUL-1.0
"""Checks delayed outcomes, recipe replay and malformed archives."""

import hashlib
import importlib
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast
from falak_ml.forecast import _auto_quantiles_io as archive
from falak_ml.forecast._auto_quantiles_io import _MAGIC


def _data(size=40):
    return pd.DataFrame(
        {
            "ds": pd.date_range("2023-01-01", periods=size),
            "available_at": pd.date_range("2023-01-02", periods=size),
            "y": 10 + np.sin(np.arange(size)),
        }
    )


def _forest(models=None):
    if models is None:
        options = dict(
            estimator=ensemble.ExtraTreesRegressor(
                n_estimators=3, random_state=1
            ),
            windows=(),
            lags=(1, 2),
        )
        models = {
            "direct": forecast.forest_quantiles(**options),
            "simulated": forecast.forest_samples(samples=8, **options),
        }
    return forecast.auto_quantiles(
        _data(),
        models=models,
        horizon=(1, 3),
        step=1,
        windows=2,
        horizon_weight=(1, 0, 2),
        average="macro",
        max_history=10,
        by=("horizon",),
        min_samples=1,
    )


def _equal(original, restored):
    for name in ("future", "validation", "leaderboard", "fits"):
        pd.testing.assert_frame_equal(
            getattr(original, name), getattr(restored, name)
        )


@pytest.mark.parametrize("scaled", [False, True])
def test_masked_models_keep_their_settings(scaled, tmp_path):
    """Saves numbers and settings only, no Python objects."""
    model = forecast.quantile_regression(
        estimator_factory=lambda level: ensemble.HistGradientBoostingRegressor(
            loss="quantile", quantile=level, max_iter=3, random_state=0
        ),
        strategy="masked",
        lags=(1, 2),
        max_samples=50,
    )
    if scaled:
        model = forecast.transform(model, scale="mean_abs")
    result = _forest({"masked": model})
    path = tmp_path / "sales.falak"
    result.save(path, data_only=True)
    _equal(result, forecast.AutoQuantiles.load(path))


def test_other_transforms_save_as_python_objects(tmp_path):
    """The numbers-only format knows one way to scale masked models."""
    model = forecast.quantile_regression(strategy="masked", lags=(1, 2))
    result = _forest({"masked": forecast.transform(model, scale="minmax")})
    with pytest.raises(ValueError, match="Model 'masked' .*trusted=True"):
        result.save(tmp_path / "sales.falak", data_only=True)


def test_delayed_refresh(tmp_path):
    result = _forest()
    path = tmp_path / "sales.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(str(path))
    _equal(result, restored)
    updated = _data(42)
    _equal(result.refresh(updated), restored.refresh(updated))
    pd.testing.assert_frame_equal(
        result.predict_quantiles(updated),
        restored.predict_quantiles(updated),
    )
    with pytest.raises(ValueError, match="before the selection cutoff"):
        restored.refresh(_data(39))
    restored.save(path)
    _equal(result, forecast.AutoQuantiles.load(path))


@pytest.mark.parametrize("category", [DeprecationWarning, RuntimeWarning])
def test_library_deprecations(tmp_path, monkeypatch, category):
    """A dependency's deprecation notice must not reject a valid archive."""
    result = _forest()
    path = tmp_path / "sales.falak"
    result.save(path)
    restore = archive._restore  # pylint: disable=protected-access

    def warn(*args):
        warnings.warn("From a dependency", category, stacklevel=2)
        return restore(*args)

    monkeypatch.setattr(archive, "_restore", warn)
    if category is DeprecationWarning:
        _equal(result, forecast.AutoQuantiles.load(path))
    else:
        with pytest.raises(ValueError, match="Invalid quantile archive"):
            forecast.AutoQuantiles.load(path)


def test_all_recipes(tmp_path):
    data = _data().drop(columns="available_at")
    result = forecast.auto_quantiles(
        data, horizon=1, windows=1, preset="all", quantiles=(0.2, 0.8)
    )
    assert set(result.leaderboard.model) >= {
        "direct",
        "stacked",
        "recursive",
        "forest_quantiles",
        "forest_samples",
    }
    path = tmp_path / "complete"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    _equal(result, restored)
    pd.testing.assert_frame_equal(
        result.future, restored.predict_quantiles(data)
    )

    original = path.read_bytes()
    encoded = json.loads(original[len(_MAGIC) + 32 :])
    encoded["models"]["recursive"]["seed"] = None
    _rewrite(path, encoded)
    with pytest.raises(ValueError):
        forecast.AutoQuantiles.load(path)


@pytest.mark.parametrize(
    ("trees", "name"),
    [
        (ensemble.GradientBoostingRegressor, "alpha"),
        (ensemble.HistGradientBoostingRegressor, "quantile"),
    ],
)
def test_saved_trees_keep_the_probability_they_were_fitted_for(
    tmp_path, trees, name
):
    def factory(level):
        return trees(loss="quantile", random_state=3, **{name: level})

    model = forecast.quantile_regression((0.2, 0.8), estimator_factory=factory)
    result = forecast.auto_quantiles(
        _data(), {"trees": model}, quantiles=(0.2, 0.8), horizon=2, windows=2
    )
    path = tmp_path / "sales.falak"
    result.save(path, data_only=True)
    restored = forecast.AutoQuantiles.load(path)
    _equal(result, restored)
    updated = _data(42)
    _equal(result.refresh(updated), restored.refresh(updated))

    original = path.read_bytes()
    for setting, value, problem in (
        (name, 0.32, "loss at the declared level"),
        ("loss", "squared_error", "loss at the declared level"),
        ("extra", 1, "parameter names"),
    ):
        encoded = json.loads(original[len(_MAGIC) + 32 :])
        encoded["models"]["trees"]["parameters"][0][setting] = value
        _rewrite(path, encoded)
        with pytest.raises(ValueError, match=problem):
            forecast.AutoQuantiles.load(path)


def test_training_budget_survives_a_file_without_objects(tmp_path):
    """The limit on training rows is stored as numbers and read back."""
    budget = forecast.TrainingBudget(max_num_samples=12, seed=3)
    model = forecast.quantile_regression(
        (0.2, 0.8), strategy="stacked", training_budget=budget, lags=(1, 2)
    )
    result = forecast.auto_quantiles(
        _data(), {"small": model}, quantiles=(0.2, 0.8), horizon=2, windows=2
    )
    path = tmp_path / "sales.falak"
    result.save(path, data_only=True)
    restored = forecast.AutoQuantiles.load(path)
    _equal(result, restored)
    updated = _data(42)
    _equal(result.refresh(updated), restored.refresh(updated))


def test_presets():
    for preset, expected in (
        ("forest", {"forest_quantiles", "forest_samples"}),
        ("boosted", {"direct", "stacked", "masked"}),
    ):
        result = forecast.auto_quantiles(
            _data().drop(columns="available_at"),
            horizon=1,
            windows=1,
            preset=preset,
            ensemble=False,
        )
        assert set(result.leaderboard.model) == expected
    for preset in ("unknown", ["forest"]):
        with pytest.raises(ValueError):
            forecast.auto_quantiles(
                _data(), horizon=1, windows=1, preset=preset
            )
    with pytest.raises(ValueError):
        forecast.auto_quantiles(
            _data(),
            horizon=1,
            windows=1,
            preset="forest",
            models={"a": forecast.forest_quantiles()},
        )


@pytest.fixture(name="valid", scope="module")
def valid_fixture(tmp_path_factory):
    path = tmp_path_factory.mktemp("archive") / "valid"
    _forest().save(path)
    return path.read_bytes()


def _rewrite(path, data):
    blob = json.dumps(data).encode()
    path.write_bytes(_MAGIC + hashlib.sha256(blob).digest() + blob)


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("config", "horizon"), [1, 2]),
        (("config", "freq"), "W"),
        (("config", "windows"), 3),
        (("config", "ensemble"), "False"),
        (("config", "extra"), "unknown"),
        (("config", "horizon"), [1, 200000]),
        (("config", "known"), ["ds"]),
        (("config", "quantiles"), [0.9, 0.5, 0.1]),
        (("config", "step"), 2),
        (("config", "max_history"), 11),
        (("models", "simulated", "parameters", "max_depth"), 600),
        (("models", "simulated", "parameters", "criterion"), []),
        (("models", "simulated", "spec", "lags"), list(range(1, 4100))),
        (("models", "direct", "paths"), 1),
        (("live", 0, 10), 3.0),
        (("live", 0, 5), 300.0),
        (("models", "simulated", "parameters", "n_estimators"), 50000),
        (("models", "simulated", "parameters", "max_depth"), -10),
        (("models", "simulated", "parameters", "n_jobs"), -1),
        (("models", "simulated", "parameters", "random_state"), None),
        (("models", "simulated", "parameters", "criterion"), "invalid"),
        (("models", "simulated", "parameters", "func"), "unsafe"),
        (("models", "simulated", "spec", "kind"), "custom"),
        (("models", "simulated", "paths"), 100001),
        (("models", "simulated", "kind"), "other"),
        (("models", "simulated", "levels"), [0.9, 0.1]),
        (("history", 0, 10), 12345.0),
        (("history", 0, 0), "different"),
        (("history", 0, 1), "1902-01-01"),
        (("history", 0, 2), "1902-01-01"),
        (("history", 0, 5), float("nan")),
        (("history", 0, 7), "1902-01-01"),
        (("history", 0, 8), -2),
        (("history", 0, 11), "1902-01-01"),
        (("history", 0, 12), 0.7),
        (("history", 0), []),
        (("live", 0, 4), "0"),
        (("live", 0, 6), 2),
        (("leaderboard", 0, 2), 0.0),
        (("live",), []),
        (("history",), []),
        (("models",), []),
        (("other",), 1),
    ],
)
def test_rejects_damaged_metadata(valid, tmp_path, keys, value):
    path = tmp_path / "bad"
    data = json.loads(valid[len(_MAGIC) + 32 :])
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    _rewrite(path, data)
    with pytest.raises(ValueError):
        forecast.AutoQuantiles.load(path)


def test_rejects_invalid_bytes(tmp_path, valid, monkeypatch):
    path = tmp_path / "short"
    for damaged in (b"other", valid[:-1]):
        path.write_bytes(damaged)
        with pytest.raises(ValueError):
            forecast.AutoQuantiles.load(path)
    _rewrite(path, [[]])
    with pytest.raises(ValueError):
        forecast.AutoQuantiles.load(path)
    path.write_bytes(valid)
    monkeypatch.setattr(archive, "_LIMIT", 120)
    with pytest.raises(ValueError, match="size"):
        forecast.AutoQuantiles.load(path)
    with pytest.raises(ValueError, match="64 MiB"):
        _forest().save(path, data_only=True)
    assert path.read_bytes() == valid


def test_rejects_custom_callables(tmp_path):
    native = forecast.forest_quantiles(lags=(1,), windows=())

    def custom(*args, **kwargs):
        return native(*args, **kwargs)

    result = _forest({"custom": custom})
    with pytest.raises(ValueError):
        result.save(tmp_path / "custom", data_only=True)


def test_broken_rows(tmp_path, valid):
    path = tmp_path / "broken"
    for key, value in [(0, " "), (1, "2020-03-04T00:00:00"), (8, 4)]:
        data = json.loads(valid[len(_MAGIC) + 32 :])
        for row in data["live"]:
            row[key] = value
        _rewrite(path, data)
        with pytest.raises(ValueError):
            forecast.AutoQuantiles.load(path)
    data = json.loads(valid[len(_MAGIC) + 32 :])
    data["live"].pop()
    _rewrite(path, data)
    with pytest.raises(ValueError):
        forecast.AutoQuantiles.load(path)


def test_old_archive_replays_original_weights_until_refresh(tmp_path):
    """Replaying a comparison preserves the objective used when it was run."""
    # pylint: disable=protected-access
    current = _forest()
    module = importlib.import_module("falak_ml.forecast.auto_quantiles")
    previous = module._finish(
        current._history,
        current._live,
        current._models,
        current._levels,
        current._options,
        current._schema,
        current._policy,
        legacy=True,
    )
    path = tmp_path / "original.falak"
    previous.save(path)
    for _ in range(2):
        assert path.read_bytes().startswith(archive._LEGACY)
        restored = forecast.AutoQuantiles.load(path)
        _equal(previous, restored)
        restored.save(path)
    updated = restored.refresh(_data())
    _equal(current, updated)
    updated.save(path)
    assert path.read_bytes().startswith(_MAGIC)
