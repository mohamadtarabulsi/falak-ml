# SPDX-License-Identifier: SUL-1.0
"""Units, offsets and saved statistics of the inputs of neural models."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")
_neural_scaling = pytest.importorskip("falak_ml.forecast._neural_scaling")
_KEY = "scaling._extra_state"
_ROLES = {"known": ["promo"], "past": ["visits"], "static": ["size"]}


def _data(days=30):
    """Three shops with promotions, visits and a size that never changes."""
    rng = np.random.default_rng(3)
    index = np.repeat(np.arange(3), days)
    promo = (rng.random(3 * days) < 0.3).astype(float)
    visits = rng.normal(20, 4, 3 * days)
    return pd.DataFrame(
        {
            "unique_id": np.array(["a", "b", "c"])[index],
            "ds": list(pd.date_range("2025-01-01", periods=days)) * 3,
            "y": 50 + 10 * index + 8 * promo + np.roll(visits, 1),
            "promo": promo,
            "visits": visits,
            "size": 1.0 + index,
            "known_at": "2024-12-01",
        }
    )


def _convert(data):
    """Writes the same columns in other units."""
    return data.assign(
        promo=10_000 - 0.01 + 2_500 * data.promo,
        visits=1e6 + 0.003 * data.visits,
        size=-7 + 1e-4 * data["size"],
    )


def _model(name="tide", **options):
    if name == "tide":
        options["tide"] = {}
    if name == "tsmixer":
        options["conditional"] = True
    return forecast.neural(
        name, context=7, block_size=3, hidden_size=8, epochs=2, **options
    )


def _history(data):
    """Leaves out the last five days."""
    return data[data.ds < data.ds.max() - np.timedelta64(4, "D")]


def _future(data, known=("promo",)):
    """Returns the schedule of the last five days."""
    rows = data[data.ds > _history(data).ds.max()]
    return rows[["unique_id", "ds", *known, "known_at"]]


def _forecast(fitted, data, known=("promo",)):
    """Forecasts the last five days, which takes more than one block."""
    rows = fitted.predict(
        _history(data), horizon=5, future=_future(data, known)
    )
    return rows.prediction.to_numpy()


@pytest.mark.parametrize("name", ["tide", "tsmixer", "gru", "tft", "nlinear"])
def test_units_do_not_change_forecasts(name):
    """Prices in other units and shifted columns give the same forecasts."""
    data, other = _data(), _convert(_data())
    results = [
        _forecast(_model(name).fit(_history(rows), **_ROLES), rows)
        for rows in (data, other)
    ]
    np.testing.assert_allclose(results[0], results[1], rtol=1e-4)


def test_every_column_reaches_the_network():
    """Changing any column of the history or schedule moves the forecasts."""
    data = _data()
    fitted = _model().fit(_history(data), **_ROLES)
    before = _forecast(fitted, data)
    for name in ("promo", "visits", "size"):
        changed = data.assign(**{name: data[name] + 1})
        if name == "promo":
            changed["promo"] = 1 - data.promo
        assert np.abs(_forecast(fitted, changed) - before).max() > 1e-3


def test_columns_without_change_in_training_are_ignored():
    """An event that training never saw needs new data before it counts."""
    data = _data(40)
    late = data.ds >= "2025-01-26"
    data["event"] = (late & (data.ds.dt.day % 3 == 0)) * 5.0
    data["noise"] = np.where(late, data.visits, 3.0)
    roles = {"known": ["promo", "event"], "past": ["noise"]}
    fitted = _model().fit(data[~late], **roles)
    known = roles["known"]
    quiet = data.assign(event=0.0, noise=3.0)
    np.testing.assert_array_equal(
        _forecast(fitted, data, known), _forecast(fitted, quiet, known)
    )
    tuned = fitted.fine_tune(_history(data))
    change = _forecast(tuned, data, known) - _forecast(tuned, quiet, known)
    assert np.abs(change).max() > 0.01


def test_fine_tuning_keeps_the_scales_of_the_first_training():
    """Another level of visits must not redefine what the weights learned."""
    data = _data()
    fitted = _model("gru").fit(_history(data), **_ROLES)
    busy = data.assign(visits=3 * data.visits, size=9 * data["size"])
    tuned = fitted.fine_tune(_history(busy), learning_rate=1e-12)
    np.testing.assert_allclose(
        _forecast(tuned, busy), _forecast(fitted, busy), rtol=1e-6
    )


def test_validation_rows_do_not_set_the_scales():
    """Held-out inputs change the validation error but not the training."""
    data = _data()
    changed = data.assign(
        visits=data.visits.where(data.ds < "2025-01-28", 9e5),
        promo=data.promo.where(data.ds < "2025-01-28", 70.0),
    )
    first, second = (
        _model(validation_windows=1).fit(rows, **_ROLES).training
        for rows in (data, changed)
    )
    assert first.train_loss == second.train_loss
    assert first.validation_mae != second.validation_mae


def _earlier(fitted):
    """Gives a model the fixed input transform of the earlier version."""
    # pylint: disable=protected-access
    columns = fitted._network.scaling.columns
    fitted._network.scaling = _neural_scaling.SignedLog(columns)
    return fitted


def _inputs(fitted, data):
    """Returns the context and the decoder inputs of each block."""
    seen = []
    network = fitted._network  # pylint: disable=protected-access
    hook = network.register_forward_pre_hook(
        lambda module, inputs: seen.append([v.numpy().copy() for v in inputs])
    )
    _forecast(fitted, data)
    hook.remove()
    return seen


_RECIPES = pytest.mark.parametrize(
    "recipe, load",
    [
        (forecast.neural, forecast.load_neural),
        (forecast.joint_neural, forecast.load_joint_neural),
    ],
)


@_RECIPES
def test_later_blocks_meet_the_average_of_the_context(recipe, load):
    """The second block has no visits of its own first dates."""
    del load
    data = _data()
    model = recipe("gru", context=7, block_size=3, hidden_size=8, epochs=1)
    fitted = model.fit(_history(data), **_ROLES)
    # The last channel is the size. A joint model has one set per shop.
    visits, flags = [-3], [-2]
    if recipe is forecast.joint_neural:
        visits, flags = [-9, -7, -5], [-8, -6, -4]
    blocks = _inputs(fitted, data)
    first, (second, ahead) = blocks[0][0], blocks[1]
    usual = first[:, :, visits].mean(axis=1, keepdims=True)
    np.testing.assert_array_equal(second[:, :4, visits], first[:, 3:, visits])
    np.testing.assert_allclose(
        second[:, 4:, visits], np.repeat(usual, 3, axis=1), rtol=1e-5
    )
    assert (second[:, :, flags] == 1).all()
    assert (ahead[:, :, visits + flags] == 0).all()
    second = _inputs(_earlier(fitted), data)[1][0]
    assert (second[:, 4:, visits + flags] == 0).all()


@_RECIPES
def test_models_without_scales_keep_the_signed_log(recipe, load, tmp_path):
    """Forecasts, copies and updates of earlier models stay as they were."""
    data = _data()
    model = recipe("gru", context=7, block_size=3, hidden_size=8, epochs=1)
    old = _earlier(model.fit(_history(data), **_ROLES))
    inputs, expected = _inputs(old, data)[0][0], _forecast(old, data)
    last = _history(data).groupby("unique_id").tail(7)
    for name in ("visits", "size"):
        logs = np.log1p(last[name].to_numpy())
        assert np.isclose(inputs[..., None], logs).any(axis=(0, 1, 2)).all()
    old.save(tmp_path / "old.npz")
    with np.load(tmp_path / "old.npz") as arrays:
        assert not any(_KEY in name for name in arrays.files)
    loaded = load(tmp_path / "old.npz")
    np.testing.assert_array_equal(_forecast(loaded, data), expected)
    tuned = loaded.fine_tune(_history(data), learning_rate=1e-12)
    np.testing.assert_allclose(_forecast(tuned, data), expected, rtol=1e-6)
    # Object files hold the network itself, without the new attribute.
    del old._network.scaling  # pylint: disable=protected-access
    forecast.save_object(old, tmp_path / "model.pkl")
    opened = forecast.load_object(tmp_path / "model.pkl", trusted=True)
    np.testing.assert_array_equal(_forecast(opened, data), expected)


def test_checkpoints_without_scales_resume_with_the_signed_log(tmp_path):
    """The weights of an interrupted fit go on with the inputs they know."""
    data = _history(_data())
    path = tmp_path / "train.npz"
    model = _model(validation_windows=1)
    model.fit(data, checkpoint=path, callbacks=[lambda epoch: False], **_ROLES)
    with np.load(path) as arrays:
        entries = {k: v for k, v in arrays.items() if _KEY not in k}
        assert len(arrays.files) - len(entries) == 2
    np.savez(path, **entries)
    fitted = model.fit(data, checkpoint=path, resume=True, **_ROLES)
    assert fitted.training.epochs_run == 2
    fitted.save(tmp_path / "model.npz")
    with np.load(tmp_path / "model.npz") as arrays:
        assert _KEY not in arrays.files


def test_graphs_from_before_expect_the_signed_log(tmp_path):
    """Version 1 graphs take compressed inputs. New graphs take any unit."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    data = _data()
    model = _model("gru").fit(_history(data), **_ROLES)
    path = tmp_path / "model.onnx"
    forecast.export_onnx(model, path, horizon=5)
    rows = forecast.load_onnx(path).predict(
        _history(data), future=_future(data)
    )
    np.testing.assert_allclose(
        rows.prediction, _forecast(model, data), rtol=1e-4
    )
    expected = _forecast(_earlier(model), data)
    model._network.scaling = None  # pylint: disable=protected-access
    path = tmp_path / "old.onnx"
    forecast.export_onnx(model, path, horizon=5)
    graph = onnx.load(path)
    entry = graph.metadata_props[-1]
    entry.value = json.dumps(json.loads(entry.value) | {"version": 1})
    onnx.save(graph, path)
    rows = forecast.load_onnx(path).predict(
        _history(data), future=_future(data)
    )
    np.testing.assert_allclose(rows.prediction, expected, rtol=1e-4)


@pytest.mark.parametrize("name", ["gru", "nlinear"])
def test_joint_models_ignore_units(name, tmp_path):
    """Saved and updated joint models use the scales of the first training."""
    results = []
    for rows in (_data(), _convert(_data())):
        fitted = forecast.joint_neural(
            name, context=7, block_size=3, hidden_size=8, epochs=2
        ).fit(_history(rows), **_ROLES)
        fitted.save(tmp_path / "joint.npz")
        loaded = forecast.load_joint_neural(tmp_path / "joint.npz")
        tuned = fitted.fine_tune(_history(rows), epochs=1)
        results.append([_forecast(item, rows) for item in (loaded, tuned)])
    np.testing.assert_allclose(results[0], results[1], rtol=1e-4)
