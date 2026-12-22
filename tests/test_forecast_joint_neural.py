# SPDX-License-Identifier: SUL-1.0
"""Joint neural prediction, release guards, path sampling and portability."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.joint_neural import (
    joint_neural,
    joint_neural_samples,
    load_joint_neural,
)

from falak_ml.forecast.panel import prepare

torch = pytest.importorskip("torch")


def _data(size=34):
    dates = pd.date_range("2020", periods=size)
    frame = pd.DataFrame(
        {
            "ds": np.tile(dates, 2),
            "unique_id": np.repeat(["source", "target"], size),
            "y": np.sin(np.arange(2 * size)),
        }
    )
    return frame


@pytest.mark.parametrize("name", ["gru", "dlinear", "nlinear"])
def test_cross_series_transfer(name):
    """An independent past cannot predict the other series' random shocks."""
    data = _data(256)
    source = np.random.default_rng(23).normal(size=256)
    data["y"] = np.r_[source, 0.0, source[:-1]]
    recipe = joint_neural(
        name,
        context=6,
        epochs=35,
        learning_rate=0.01,
        calendar=False,
        likelihood=None,
        loss="mse",
    )
    last = data["ds"].max() - pd.Timedelta(11, "D")
    frozen = recipe.fit(data[data.ds < last])
    report = forecast.run(data, {"joint": frozen}, horizon=1, windows=12)
    target = report.backtest.query("unique_id == 'target' and model == 'joint'")
    assert len(target) == 12
    assert np.mean(np.abs(target.actual - target.prediction)) < 0.4
    assert np.mean(np.abs(target.actual)) > 0.6


@pytest.mark.parametrize("name", ["gru", "nlinear"])
def test_a_level_target_stays_level(name):
    """Moves of the other target leave a forecast without history of moves."""
    data = _data()
    flat = (data.unique_id == "target") & (data.ds > "2020-01-25")
    data.loc[flat, "y"] = 40.0
    recipe = joint_neural(
        name, context=8, block_size=2, epochs=1, likelihood=None
    )
    rows = recipe.fit(data).predict(data, horizon=5)
    rows = rows.set_index("unique_id").prediction
    assert (rows["target"] == 40).all()
    assert rows["source"].nunique() > 1


@pytest.mark.parametrize(
    "architecture", ["gru", "tcn", "lstm", "rnn", "mlp", "dlinear", "nlinear"]
)
def test_portable_joint_replay(architecture, tmp_path):
    data = _data()
    rng = torch.random.get_rng_state()
    model = joint_neural(
        architecture,
        context=5,
        epochs=2,
        block_size=2,
        validation_windows=2,
        patience=1,
    ).fit(data)
    assert model.training.best_epoch in (1, 2)
    path = tmp_path / "model.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as arrays:
        assert all(arrays[key].dtype.kind in "fU" for key in arrays.files)
    thawed = load_joint_neural(path)
    assert thawed.training == model.training
    shuffled = data.sample(frac=1.0, random_state=23)
    pd.testing.assert_frame_equal(
        thawed.predict(shuffled, horizon=5), model.predict(data, horizon=5)
    )
    kwargs = dict(horizon=4, num_samples=17, seed=42)
    a = model.predict_samples(data, **kwargs)
    b = thawed.predict_samples(shuffled, **kwargs)
    assert len(a) == len(b) == 2 * 4 * 17
    pd.testing.assert_frame_equal(a, b)
    assert torch.equal(rng, torch.random.get_rng_state())


def test_covariance_matches_cholesky():
    """Validate a known analytic joint Gaussian with one off-diagonal."""
    data = _data().assign(y=0.0)
    model = joint_neural(context=4, epochs=1).fit(data)
    history, future = prepare(data).window(
        data.ds.max() + pd.Timedelta(1, "D"), 1, include_releases=True
    )
    _, network = model.prepare_network(history, future, freq="D")
    for parameter in network.parameters():
        parameter.zero_()
    network.head[-1].bias[3] = 1.0
    samples = model.predict_samples(data, horizon=1, num_samples=6000)
    paths = samples.pivot(
        index="sample", columns="unique_id", values="prediction"
    )
    diag = np.log(2) + 0.05
    factor = np.array([[diag, 0], [np.tanh(1) / np.sqrt(2), diag]])
    np.testing.assert_allclose(paths.cov(), factor @ factor.T, atol=0.04)


def test_per_origin_samples():
    data = _data()
    model = joint_neural(context=4, block_size=2, epochs=1)
    recipe = joint_neural_samples(model, num_samples=10)
    draws = forecast.probabilistic(
        data, {"joint": recipe}, horizon=3, windows=2
    )
    assert len(draws) == 2 * 2 * 3 * 10
    assert draws["origin"].nunique() == 2
    points = forecast.run(data, {"joint": model}, horizon=3, windows=2)
    assert len(points.backtest.query("model == 'joint'")) == 12


def test_covariates_releases_and_prefix_revisions():
    data = _data()
    data["promo"] = np.arange(len(data)) % 5
    data["known_at"] = data["ds"] - pd.Timedelta(10, "D")
    start = data["ds"].max() - pd.Timedelta(2, "D")
    train = data[data.ds < start].copy()
    future = data[data.ds >= start].drop(columns="y")
    model = joint_neural(epochs=1, context=5).fit(train, known=["promo"])
    result = model.predict(train, horizon=3, future=future)
    changed = future.copy()
    changed.loc[changed.unique_id == "target", "promo"] += 10
    other = model.predict(train, horizon=3, future=changed)
    assert not np.allclose(
        result.query("unique_id == 'source'").prediction,
        other.query("unique_id == 'source'").prediction,
    )
    changed.loc[changed.index[-1], "known_at"] = start
    with pytest.raises(ValueError):
        model.predict(train, horizon=3, future=changed)
    with pytest.raises(ValueError):
        model.predict(train, horizon=3)
    for col in ("y", "promo", "known_at"):
        revised = train.copy()
        revised.loc[0, col] += pd.Timedelta(1, "D") if col == "known_at" else 1
        with pytest.raises(ValueError):
            model.predict(revised, horizon=3, future=future)
    report = forecast.backtest(
        data, {"joint": model}, horizon=3, windows=1, known=["promo"]
    )
    np.testing.assert_allclose(
        report.query("model == 'joint'").prediction, result.prediction
    )


def test_late_publication_bridge_and_validation():
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(1, "D")
    recipe = joint_neural(
        context=5, epochs=1, validation_windows=1, block_size=2
    )
    model = recipe.fit(data)
    final = data["ds"].max()
    assert model.cutoff == final
    assert model.schema.end == final - pd.Timedelta(1, "D")
    revised = data.copy()
    revised.loc[data.ds == final, "y"] = 1e6
    actual = model.predict(data, horizon=4)
    assert actual.ds.min() == final + pd.Timedelta(1, "D")
    pd.testing.assert_frame_equal(actual, model.predict(revised, horizon=4))
    assert model.training == recipe.fit(revised).training
    with pytest.raises(ValueError):
        forecast.run(data, {"joint": model}, horizon=1, windows=1)
    with pytest.raises(ValueError):
        model.predict(data.assign(available_at=data.ds), horizon=2)


def test_archives_reject_changes(tmp_path):
    path = tmp_path / "model.npz"
    model = joint_neural(context=4, epochs=1).fit(_data())
    model.save(path)
    with np.load(path, allow_pickle=False) as arrays:
        copies = {key: arrays[key] for key in arrays.files}
    key = next(key for key, arr in copies.items() if arr.dtype.kind == "f")
    copies[key] += 0.01
    np.savez(path, **copies)
    with pytest.raises(ValueError):
        load_joint_neural(path)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError):
        load_joint_neural(path)


def test_incompatible_modes():
    with pytest.raises(ValueError):
        joint_neural("invalid")
    with pytest.raises(ValueError):
        joint_neural(likelihood="quantile")
    with pytest.raises(ValueError):
        joint_neural_samples(joint_neural(likelihood=None))
    with pytest.raises(ValueError):
        joint_neural().fit(_data().query("unique_id == 'source'"))
    with pytest.raises(ValueError):
        joint_neural(context=48).fit(_data())


def test_validation_matches_separate_released_fit():
    """A public inference call at the inner origin reproduces its score."""
    data = _data()
    data["available_at"] = data["ds"] + pd.Timedelta(1, "D")
    config = dict(context=5, epochs=1, block_size=2, seed=5)
    result = joint_neural(validation_windows=1, **config).fit(data)
    origin = data["ds"].max() - pd.Timedelta(2, "D")
    history = data[data.ds < origin]
    predicted = joint_neural(**config).fit(history).predict(history, horizon=2)
    joined = predicted.merge(data, on=["unique_id", "ds"], validate="1:1")
    assert len(joined) == 4
    error = (joined.prediction - joined.y).abs().mean()
    assert result.training.validation_mae[0] == pytest.approx(error)
    data["known_at"] = origin
    data["promo"] = 1
    with pytest.raises(ValueError, match="validation origin"):
        joint_neural(validation_windows=1, **config).fit(data, known=["promo"])


def test_marginals_reduce_the_same_joint_samples():
    data = _data()
    model = joint_neural(
        context=5, epochs=1, block_size=2, max_batches_per_epoch=1
    ).fit(data)
    config = dict(horizon=5, num_samples=43, seed=1)
    draws = model.predict_samples(data, **config)
    levels = [0.1, 0.9]
    keys = ["unique_id", "ds"]
    quantiles = model.predict_samples(data, quantiles=levels, **config)
    expected = draws.groupby(keys)["prediction"].quantile(levels)
    points = quantiles.set_index([*keys, "quantile"])["prediction"]
    np.testing.assert_allclose(points.sort_index(), expected.sort_index())


def test_bad_publication_times_and_components():
    data = _data()
    unseen = data.ds.max() + pd.Timedelta(1, "D")
    recipe = joint_neural(context=4, epochs=1)
    with pytest.raises(ValueError, match="published history"):
        recipe.fit(data.assign(available_at=unseen))
    with pytest.raises(ValueError, match="known_at"):
        recipe.fit(data.assign(known_at=unseen, promo=1), known=["promo"])
    model = recipe.fit(data)
    with pytest.raises(ValueError, match="Target IDs"):
        model.predict(data.assign(unique_id=data.unique_id + "x"), horizon=2)
    with pytest.raises(ValueError, match="cannot contain targets"):
        model.predict(data, horizon=1, future=data.tail(2))
