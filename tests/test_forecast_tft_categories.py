# SPDX-License-Identifier: SUL-1.0
"""Trains and restores temporal fusion models with static embeddings."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_FIELDS = {
    "known": ["event"],
    "static": ["area"],
    "categorical": ["zone", "type"],
}
_WIDTHS = {"type": 1, "zone": 3}


def _data():
    day = np.arange(26)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": str(index),
                    "ds": pd.date_range("2026-01-01", periods=len(day)),
                    "y": (day + index) % 7 + 3 * index,
                    "area": 10 + index,
                    "zone": zone,
                    "type": kind,
                    "event": day % 3,
                    "known_at": "2025-12-01",
                }
            ).iloc[index:]
            for index, (zone, kind) in enumerate(
                [("west", "park"), ("east", "port"), ("north", "park")]
            )
        ],
        ignore_index=True,
    )


def _recipe(widths=tuple(_WIDTHS.items()), **options):
    pytest.importorskip("torch")
    return forecast.neural(
        "tft",
        context=8,
        block_size=3,
        hidden_size=8,
        hidden_continuous_size=3,
        epochs=2,
        categorical_embedding_sizes=widths,
        **options,
    )


@pytest.mark.parametrize(
    "sizes",
    [
        {},
        3,
        {"": 1},
        {1: 1},
        {"zone": 1.5},
        {"zone": 0},
        {"zone": True},
        ["zone"],
        [("zone", 2), ("zone", 3)],
    ],
)
def test_invalid_mapping(sizes):
    with pytest.raises(ValueError, match="categorical_embedding_sizes"):
        forecast.neural("tft", categorical_embedding_sizes=sizes)


def test_only_tft_supports_embeddings():
    with pytest.raises(ValueError, match="tft"):
        forecast.neural("gru", categorical_embedding_sizes=_WIDTHS)


@pytest.mark.parametrize("sizes", [{"zone": 1}, {**_WIDTHS, "extra": 1}])
def test_require_matching_schema(sizes):
    with pytest.raises(ValueError, match="match categorical"):
        _recipe(sizes).fit(_data(), **_FIELDS)


def test_embeddings_learn_and_stay_shared():
    data = _data()
    model = _recipe(_WIDTHS).fit(data, **_FIELDS)
    network = model._network  # pylint: disable=protected-access
    tables = [table.weight.detach().clone() for table in network.categories]
    assert [tuple(table.shape) for table in tables] == [(3, 3), (2, 1)]
    tuned = model.fine_tune(data, epochs=1)
    child = tuned._network  # pylint: disable=protected-access
    for parent, before, after in zip(
        network.categories, tables, child.categories
    ):
        np.testing.assert_array_equal(parent.weight.detach(), before)
        assert (before != after.weight.detach()).any(dim=1).all()
    future = model.future_frame(data, horizon=4).assign(
        event=0.0, known_at="2026-01-01"
    )
    predicted = model.predict(data, horizon=4, future=future)
    different = model.predict(
        data.assign(zone="east"), horizon=4, future=future
    )
    assert np.isfinite(predicted.prediction).all()
    assert not np.allclose(predicted.prediction, different.prediction)
    with pytest.raises(ValueError, match="unknown category"):
        model.predict(data.assign(zone="south"), horizon=4, future=future)


def test_quantile_lookup_and_reports(tmp_path):
    """Trace both selection layers after reloading a probability model."""
    data = _data()
    recipe = _recipe(
        likelihood="quantile",
        quantile_levels=[0.1, 0.5, 0.9],
        add_relative_index=True,
        calendar=False,
    )
    checkpoint = tmp_path / "resume.npz"
    dataclasses.replace(recipe, epochs=1).fit(
        data, checkpoint=checkpoint, **_FIELDS
    )
    model = recipe.fit(data, checkpoint=checkpoint, resume=True, **_FIELDS)
    path = tmp_path / "weights.npz"
    model.save(path)
    saved = forecast.load_neural(path)
    assert saved.recipe == recipe
    subset = data[data.unique_id == "0"]
    future = saved.future_frame(subset, horizon=3).assign(
        event=0.0, known_at="2026-01-01"
    )
    network = saved._network.network  # pylint: disable=protected-access
    inputs = []

    def capture(unused_layer, args):
        inputs.append(args[0].detach().numpy())

    with (
        network.past.weights[0].register_forward_pre_hook(capture),
        network.future.weights[0].register_forward_pre_hook(capture),
    ):
        actual = saved.predict_quantiles(subset, horizon=3, future=future)
    expected = recipe.fit(data, **_FIELDS).predict_quantiles(
        subset, horizon=3, future=future
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert len(inputs) == 2
    encoder, decoder = inputs[0], inputs[1]
    for table, (name, levels), start in zip(
        network.categories, saved.fields.vocabulary, [3, 6]
    ):
        level = levels.index(subset[name].iloc[0])
        vector = table.weight.detach().numpy()[level]
        for values in (encoder, decoder):
            np.testing.assert_array_equal(
                values[0, 0, start : start + len(vector)], vector
            )
    np.testing.assert_allclose(encoder[:, 0, -2], [-0.8, 0.0, 0.8])
    np.testing.assert_allclose(decoder[:, 0, -1], [-0.8, 0.0, 0.8])
    np.testing.assert_allclose(encoder[0, :, -1], np.arange(8) / 7)
    selection = saved.report(subset, horizon=3, future=future).selection
    for _, group in selection.groupby(["stage", "ds", "condition"]):
        assert {"category:zone", "category:type", "probability"}.issubset(
            group.feature
        )
        assert group.weight.sum() == pytest.approx(1)


def test_legacy_one_hot_archive(tmp_path):
    data = _data()
    model = _recipe(None).fit(data, **_FIELDS)
    path = tmp_path / "legacy.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    metadata = json.loads(weights["metadata"].item())
    del metadata["recipe"]["categorical_embedding_sizes"]
    np.savez(path, **{**weights, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    future = loaded.future_frame(data, horizon=2).assign(
        event=0.0, known_at="2026-01-01"
    )
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=2, future=future),
        loaded.predict(data, horizon=2, future=future),
        check_exact=True,
    )
