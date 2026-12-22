# SPDX-License-Identifier: SUL-1.0
"""Pooled neural windows over series and release dates."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _neural_panel as pooled

torch = pytest.importorskip("torch")

_FIELDS = {
    "known": ["promo"],
    "static": ["size"],
    "categorical": ["kind"],
    "past": ["returns"],
}


def _history(freq="D"):
    dates = pd.date_range("2024-01-01", periods=12, freq=freq)
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 12 + ["b"] * 9,
            "ds": [*dates, *dates[1:-2]],
            "y": np.arange(1, 22),
            "kind": ["school"] * 12 + ["office"] * 9,
            "size": [300] * 12 + [50] * 9,
            "returns": np.arange(21) - 8,
            "promo": np.arange(21) % 3,
            "known_at": "2023-12-30",
        }
    )


def _recipe(name="gru", **kwargs):
    return forecast.neural(name, context=4, block_size=2, epochs=1, **kwargs)


@pytest.mark.parametrize("name", ["gru", "tft", "deepar", "patchtst"])
def test_pooled_save_load(tmp_path, name):
    """Preserve the vocabulary, channels and two extra steps for b."""
    data = _history().sample(frac=1, random_state=10)
    model = _recipe(name).fit(data, **_FIELDS)
    assert model.fields.vocabulary == (("kind", ("office", "school")),)
    future = model.future_frame(data, horizon=3).assign(
        promo=1, known_at="2024-01-12"
    )
    assert future.groupby("unique_id").size().to_dict() == {"a": 3, "b": 5}
    result = model.predict(data, horizon=3, future=future)
    assert result.unique_id.tolist() == ["a"] * 3 + ["b"] * 3
    assert result.ds.dt.day.tolist() == [13, 14, 15] * 2
    assert np.isfinite(result.prediction).all()
    path = tmp_path / "pooled.npz"
    model.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.fields == model.fields
    actual = loaded.predict(data, horizon=3, future=future.iloc[::-1])
    pd.testing.assert_frame_equal(actual, result)
    # Supplying a subset must retain its fitted category index.
    one = loaded.predict(
        data[data.unique_id == "a"], horizon=3, future=future.iloc[:3]
    )
    pd.testing.assert_frame_equal(one, result.iloc[:3])


def test_no_padding_or_future_observations_in_windows(monkeypatch):
    # pylint: disable=import-outside-toplevel,protected-access
    """Only complete windows contribute and the decoder lacks future returns."""
    from falak_ml.forecast import _neural_backend as backend
    from falak_ml.forecast import _neural_objective

    original = backend._loss
    batches = []

    def record(context, network, targets, known, loss):
        batches.append(targets.numpy())
        history, future, *_ = _neural_objective.inputs_for(
            targets[:, :context], known, False, network.layout, False
        )
        assert history[:, :, 3].eq(1).all()
        assert future[:, :, 1:3].eq(0).all()
        assert history[:, :, 4].gt(0).all()
        assert future[:, :, -2:].sum(dim=2).eq(1).all()
        # Autoregressive inputs use the previous observation at each step.
        _, ahead, *_ = _neural_objective.inputs_for(
            targets[:, :context], known, False, network.layout, True
        )
        assert ahead[:, 0, 2].eq(1).all()
        assert ahead[:, 1, 2].eq(0).all()
        return original(context, network, targets, known, loss)

    monkeypatch.setattr(backend, "_loss", record)
    _recipe(calendar=False).fit(_history(), **_FIELDS)
    starts = sorted(np.vstack(batches)[:, 0])
    assert starts == [*range(1, 8), *range(13, 17)]


def test_validation_releases_and_common_end():
    """Hold out a shared block across unequal lengths with a release gap."""
    data = _history()
    recipe = _recipe(validation_windows=1)
    with pytest.raises(ValueError, match="common end"):
        recipe.fit(data, **_FIELDS)
    rows = data[data.ds.dt.day <= 10].copy()
    rows["available_at"] = rows["ds"] + np.timedelta64(1, "D")
    rows.loc[rows.ds.dt.day > 8, "available_at"] = rows.ds
    model = recipe.fit(rows, **_FIELDS)
    assert np.isfinite(model.training.validation_mae).all()
    with pytest.raises(ValueError, match="validation origin"):
        recipe.fit(rows.assign(known_at="2024-01-09"), **_FIELDS)


def test_contract_and_future_availability():
    """Check publication cutoffs before making predictions."""
    data = _history()
    model = _recipe().fit(data, **_FIELDS)
    future = model.future_frame(data, horizon=1).assign(
        promo=3, known_at="2024-01-10"
    )
    with pytest.raises(ValueError, match="fitted.predict"):
        model(data, future, freq="D")
    with pytest.raises(ValueError, match="exactly one"):
        model.predict(data, horizon=1, future=future.iloc[:2])
    with pytest.raises(ValueError, match="known_at"):
        model.predict(
            data, horizon=1, future=future.assign(known_at="2024-01-13")
        )
    with pytest.raises(ValueError, match="unknown category"):
        model.predict(data.assign(kind="store"), horizon=1, future=future)
    with pytest.raises(ValueError, match="without y"):
        model.predict(data, horizon=1, future=future.assign(y=0))
    with pytest.raises(ValueError, match="training cutoff"):
        model.future_frame(data[data.unique_id == "b"], horizon=1)
    short = data.groupby("unique_id").tail(3)
    with pytest.raises(ValueError, match="4 periods"):
        model.future_frame(short, horizon=2)
    with pytest.raises(ValueError, match="available_at"):
        model.future_frame(data.assign(available_at="2024-01-13"), horizon=1)
    with pytest.raises(ValueError, match="known_at"):
        _recipe().fit(data.assign(known_at="2024-01-13"), **_FIELDS)
    with pytest.raises(ValueError, match="constant"):
        _recipe().fit(data.assign(size=data.y), **_FIELDS)
    with pytest.raises(ValueError, match="finite"):
        _recipe().fit(data.assign(returns=np.nan), **_FIELDS)
    with pytest.raises(ValueError, match="6 periods"):
        _recipe().fit(short, **_FIELDS)


@pytest.mark.parametrize("freq", ["D", "MS"])
def test_uneven_plain_series(freq):
    """Check shared origins including calendar frequencies."""
    data = _history(freq)
    model = _recipe(calendar=False).fit(data, freq=freq)
    result = model.predict(data, horizon=1)
    assert result.ds.nunique() == 1
    assert result.ds.iloc[0] > data.ds.max()
    shifted = data.copy()
    shifted.loc[data.unique_id == "b", "ds"] += np.timedelta64(1, "h")
    with pytest.raises(ValueError, match="aligned dates"):
        model.predict(shifted, horizon=1)


@pytest.mark.parametrize(
    "fields",
    [
        [],
        {"vocabulary": [["category", ["b", "a"]]]},
        {"past": ["promo"]},
    ],
)
def test_invalid_checkpoint_fields(fields):
    """Reject ambiguous feature ordering in saved metadata."""
    with pytest.raises(ValueError):
        pooled.restore({"fields": fields}, "D", ["promo"])


@pytest.mark.parametrize(
    ("name", "likelihood"),
    [("deepar", "gaussian"), ("gru", "quantile"), ("wavenet", "poisson")],
)
def test_paths_across_bridges_and_reloaded_weights(tmp_path, name, likelihood):
    """Preserve sample IDs and apply the correct quantile aggregation rule."""
    data = _history()
    recipe = _recipe(name, likelihood=likelihood)
    model = recipe.fit(data, **_FIELDS)
    future = model.future_frame(data, horizon=3).assign(
        promo=1, known_at="2024-01-12"
    )
    options = {
        "horizon": 3,
        "future": future,
        "num_samples": 11,
        "seed": 2**32 - 1,
    }
    paths = model.predict_samples(data, **options)
    assert paths["unique_id"].tolist() == ["a"] * 33 + ["b"] * 33
    assert (
        paths["ds"].dt.day.tolist() == np.repeat([13, 14, 15] * 2, 11).tolist()
    )
    assert paths["sample"].tolist() == list(range(11)) * 6
    assert np.isfinite(paths["prediction"]).all()
    path = tmp_path / "pooled.npz"
    model.save(path)
    saved = forecast.load_neural(path)
    result = saved.predict_samples(data.iloc[::-1], **options)
    pd.testing.assert_frame_equal(paths, result)
    levels = [0.85, 0.5, 0.15]
    estimated = model.predict_samples(data, quantiles=levels, **options)
    assert estimated["quantile"].tolist() == levels * 6
    expected = np.quantile(
        paths["prediction"].to_numpy().reshape(-1, 11),
        levels,
        axis=1,
        method="inverted_cdf" if likelihood == "poisson" else "linear",
    )
    np.testing.assert_allclose(estimated["prediction"], expected.T.ravel())


def test_panel_sampling_requires_valid_inputs():
    """Apply normal publication and sampling checks before inference."""
    data = _history()
    with pytest.raises(ValueError, match="likelihood"):
        _recipe().fit(data, **_FIELDS).predict_samples(data, horizon=1)
    model = _recipe("deepar").fit(data, **_FIELDS)
    with pytest.raises(ValueError, match="seed"):
        model.predict_samples(data, horizon=1, seed=True)
    with pytest.raises(ValueError, match="num_samples"):
        model.predict_samples(data, horizon=1, num_samples=-1)
    with pytest.raises(ValueError, match="quantiles"):
        model.predict_samples(data, horizon=1, quantiles=[0, 1])
    future = model.future_frame(data, horizon=1).assign(
        promo=1, known_at="2024-01-13"
    )
    with pytest.raises(ValueError, match="known_at"):
        model.predict_samples(data, horizon=1, future=future)


@pytest.mark.parametrize("freq", ["D", "MS"])
def test_staggered_forecasts_agree_with_separate_cutoffs(freq):
    """A late series may contribute only through the earlier issue date."""
    history = _history(freq)
    recipe = _recipe("tft")
    dates = pd.date_range("2024-01-01", periods=14, freq=freq)
    future = pd.DataFrame(
        {
            "unique_id": ["a", "a", "b", "b"],
            "ds": dates[[12, 13, 10, 11]],
            "promo": [1, 2, 3, 4],
            "known_at": "2023-12-30",
        }
    )
    forecasts = forecast.predict_staggered(
        history.iloc[::-1],
        recipe,
        horizon=2,
        future=future.iloc[::-1],
        freq=freq,
        **_FIELDS,
    )
    assert forecasts.model.tolist() == ["tft"] * 4
    assert forecasts.horizon.tolist() == [1, 2, 1, 2]
    assert forecasts.n_train.tolist() == [9, 9, 12, 12]
    assert forecasts.origin.tolist() == list(dates[[10, 10, 12, 12]])
    for key, group in forecasts.groupby("unique_id"):
        before = history[history.ds < group.origin.iloc[0]]
        trained = recipe.fit(before, freq=freq, **_FIELDS)
        result = trained.predict(
            before[before.unique_id == key],
            horizon=2,
            future=future[future.unique_id == key],
        )
        np.testing.assert_allclose(result.prediction, group.prediction)


def test_staggered_does_not_see_late_observations_or_targets():
    """Delay on a donor affects every request at the same issue date."""
    data = _history()
    data["available_at"] = data.ds
    data.loc[data.ds.dt.day == 8, "available_at"] = "2024-01-09"
    recipe = _recipe()
    config = dict(horizon=2, windows=2, step=1, **_FIELDS)
    backtest = forecast.backtest_staggered(data, recipe, **config)
    assert len(backtest) == 8
    assert np.isfinite(backtest.prediction).all()
    first_two = backtest[backtest.origin.dt.day <= 9]
    assert first_two.train_end.dt.day.tolist() == [7] * 4
    assert first_two.bridge.tolist() == [0, 0, 1, 1]
    assert first_two.reference.tolist() == [18] * 4
    data.loc[data.ds.dt.day >= 8, ["returns", "y"]] *= 100
    changed = forecast.backtest_staggered(data, recipe, **config)
    pd.testing.assert_series_equal(
        changed.prediction.iloc[:4], first_two.prediction
    )
    assert not changed.actual.iloc[:4].equals(first_two.actual)


def test_staggered_uses_two_bridges_for_one_issue():
    """Predict only beyond the shared origin, including in quantile mode."""
    data = _history()
    data = data[data.ds.dt.day <= 10].copy()
    data["available_at"] = data.ds
    data.loc[
        (data.unique_id == "a") & (data.ds.dt.day == 9), "available_at"
    ] = "2024-01-11"
    recipe = _recipe(likelihood="quantile")
    result = forecast.predict_staggered(data, recipe, horizon=2)
    assert result.ds.dt.day.tolist() == [11, 12] * 2
    assert result.horizon.tolist() == [1, 2] * 2
    assert result.train_end.dt.day.tolist() == [8, 8, 10, 10]
    assert result.bridge.tolist() == [2, 2, 0, 0]
    assert result.reference.tolist() == [8, 8, 21, 21]
    released = data[(data.unique_id == "b") | (data.ds.dt.day <= 8)]
    manual = recipe.fit(released).predict(released, horizon=2)
    np.testing.assert_allclose(result.prediction, manual.prediction)


def test_staggered_rejects_late_schedules_and_misaligned_validation():
    """Both training and prediction check known_at against the issue time."""
    data = _history()
    with pytest.raises(ValueError, match="common end"):
        forecast.predict_staggered(data, _recipe(validation_windows=1))
    for day in [3, 10]:
        delayed = data.copy()
        delayed.loc[data.ds.dt.day == day, "known_at"] = "2024-01-10"
        with pytest.raises(ValueError, match="known_at"):
            forecast.backtest_staggered(
                delayed, _recipe(), windows=1, **_FIELDS
            )
