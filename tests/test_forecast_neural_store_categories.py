# SPDX-License-Identifier: SUL-1.0
"""Checks categorical inputs across external windows and saved forecasts."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _series():
    dates = pd.date_range("2026-01-01", periods=8)
    frames = []
    for i, (category, region) in enumerate((("z", 3), ("b", -7), ("d", 3))):
        days = np.arange(1 - i % 2, 8)
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": str(i),
                    "ds": dates[days],
                    "y": 2 + (days + i * 3) % 7,
                    "shop": category,
                    "region": region,
                    "area": 3 + i,
                    "rain": 2 * days + i,
                    "mass": days + 1,
                    "promo": days % 2,
                    "known_at": "2025-12-01",
                }
            )
        )
    return frames


def _recipe(name="gru", sizes="auto", validation_windows=0):
    return forecast.neural(
        name,
        context=3,
        block_size=2,
        epochs=2,
        hidden_size=8,
        batch_size=4,
        validation_windows=validation_windows,
        static_embeddings=sizes,
    )


@pytest.mark.parametrize(
    "name,sizes",
    [
        ("gru", None),
        ("gru", "auto"),
        ("tft", {"region": 1, "shop": 3}),
    ],
)
def test_store_matches_pooled_model(name, sizes, tmp_path):
    """Use sorted vocabularies for unequal histories and held-out rows."""
    frames = _series()
    train = [
        rows.iloc[i : i + 5] for rows in frames for i in range(len(rows) - 6)
    ]
    options = dict(
        known=["promo"],
        past=["rain"],
        static=["area"],
        categorical=["shop", "region"],
        sample_weight="mass",
    )
    model = _recipe(name, sizes, validation_windows=1)
    checkpoint = tmp_path / "best.npz"
    fitted = forecast.fit_from_store(
        model,
        train,
        validation=[rows.iloc[-5:] for rows in frames],
        validation_weight="mass",
        best_checkpoint=checkpoint,
        **options,
    )
    expected = model.fit(pd.concat(frames, ignore_index=True), **options)
    np.testing.assert_allclose(
        fitted.training.validation_mae, expected.training.validation_mae
    )
    assert fitted.fields.vocabulary == (
        ("shop", ("b", "d", "z")),
        ("region", (-7, 3)),
    )
    saved = forecast.load_neural(checkpoint)
    future = [
        saved.future_frame(rows, horizon=2).assign(
            promo=0, known_at="2025-12-01"
        )
        for rows in frames
    ]
    predictions = forecast.predict_from_store(
        saved, frames, horizon=2, future=future
    )
    for rows, ahead, actual in zip(frames, future, predictions, strict=True):
        pd.testing.assert_frame_equal(
            actual, expected.predict(rows, horizon=2, future=ahead)
        )
    with pytest.raises(ValueError, match="unknown category"):
        saved.predict(frames[0].assign(shop="new"), horizon=2, future=future[0])


def test_store_category_consistency():
    """Check raw labels across windows, including the validation partition."""
    frames = _series()
    first = frames[0].iloc[:5]
    changed = frames[0].iloc[-5:].assign(shop="changed")
    with pytest.raises(ValueError, match="Static features changed"):
        forecast.fit_from_store(
            _recipe(), [first, changed], categorical=["shop"]
        )
    with pytest.raises(ValueError, match="Static features changed"):
        forecast.fit_from_store(
            _recipe(validation_windows=1),
            [first],
            validation=[changed],
            categorical=["shop"],
        )
    with pytest.raises(ValueError, match="string or integer categories"):
        forecast.fit_from_store(
            _recipe(),
            [first, frames[1].iloc[:5].assign(shop=0)],
            categorical=["shop"],
        )
    with pytest.raises(ValueError, match="static_embeddings"):
        forecast.fit_from_store(_recipe(), [first])
    with pytest.raises(ValueError, match="separate weight"):
        forecast.fit_from_store(
            _recipe(), [first], categorical=["region"], sample_weight="region"
        )


def test_store_detects_changed_labels():
    """A repeated read cannot change labels even when both codes are zero."""
    first = _series()[0].iloc[:5]

    class Store:
        """Returns a changed label on the first training batch."""

        reads = 0

        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            self.reads += 1
            return first.assign(shop=str(self.reads))

    with pytest.raises(ValueError, match="contents changed"):
        forecast.fit_from_store(_recipe(), Store(), categorical=["shop"])


def test_store_resume_categories(tmp_path):
    """Resume only when every ID maps to its original category."""
    frames = [rows.iloc[-5:] for rows in _series()]
    model = _recipe()
    options = dict(categorical=["shop"], checkpoint=tmp_path / "resume.npz")
    forecast.fit_from_store(
        dataclasses.replace(model, epochs=1), frames, **options
    )
    swapped = [
        frames[0],
        frames[1].assign(shop="d"),
        frames[2].assign(shop="b"),
    ]
    with pytest.raises(ValueError):
        forecast.fit_from_store(model, swapped, resume=True, **options)
    resumed = forecast.fit_from_store(model, frames, resume=True, **options)
    expected = forecast.fit_from_store(model, frames, categorical=["shop"])
    pd.testing.assert_frame_equal(
        resumed.predict(frames[1], horizon=2),
        expected.predict(frames[1], horizon=2),
    )
