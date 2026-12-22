# SPDX-License-Identifier: SUL-1.0
"""Checks warm starts, release masks and frozen neural feature layouts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")

_FIELDS = {
    "known": ["price"],
    "static": ["area"],
    "categorical": ["region"],
    "past": ["visits"],
}


def _series(key, start, end, region="west"):
    days = np.arange(start, end + 1)
    dates = pd.date_range(f"2026-01-{start:02d}", periods=len(days))
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": dates,
            "y": days * 3 + days % 7,
            "area": 100 + start,
            "region": region,
            "visits": days * 4,
            "price": 10 + days % 2,
            "known_at": "2025-12-10",
            "available_at": dates,
        }
    )


def _recipe(name="gru", **kwargs):
    return forecast.neural(
        name, epochs=2, context=3, block_size=2, hidden_size=8, **kwargs
    )


def _panel():
    return pd.concat(
        [_series("a", 1, 12, "east"), _series("b", 3, 10)], ignore_index=True
    )


def test_from_saved_parent_to_new_series(tmp_path):
    """A new store shares its region with the second fitted category."""
    original = _recipe("tft", likelihood="quantile").fit(_panel(), **_FIELDS)
    path = tmp_path / "initial.npz"
    original.save(path)
    parent = forecast.load_neural(path)
    assert parent.training is None
    data = pd.concat(
        [_series("b", 3, 16), _series("c", 8, 19)], ignore_index=True
    ).sample(frac=1, random_state=2)
    future = parent.future_frame(data, horizon=2).assign(
        price=9, known_at="2026-01-13"
    )

    def quantiles(model):
        return model.predict_quantiles(data, horizon=2, future=future)

    before = quantiles(parent)
    pd.testing.assert_frame_equal(quantiles(original), before)
    child = parent.fine_tune(
        data, learning_rate=0.01, new_only=True, device="cpu"
    )
    assert child.fields == parent.fields
    assert child.fields.vocabulary == (("region", ("east", "west")),)
    assert child.cutoff == pd.Timestamp("2026-01-19")
    assert parent.cutoff == pd.Timestamp("2026-01-12")
    assert child.training.epochs_run == 1
    assert child.recipe.learning_rate == 0.01
    result = quantiles(child)
    assert set(result.ds.dt.day) == {20, 21}
    assert not np.allclose(result.prediction, before.prediction)
    pd.testing.assert_frame_equal(quantiles(parent), before, check_exact=True)
    child.save(tmp_path / "child.npz")
    restored = forecast.load_neural(tmp_path / "child.npz")
    pd.testing.assert_frame_equal(quantiles(restored), result)
    replay = original.fine_tune(data, learning_rate=0.01, new_only=True)
    pd.testing.assert_frame_equal(quantiles(replay), result)


def test_starts_from_fitted_weights():
    """A nearly zero step preserves the parent's predictions."""
    data = _series("a", 1, 18)
    previous = _recipe().fit(data.head(10))
    tuned = previous.fine_tune(data, learning_rate=1e-30)
    initial = _recipe(learning_rate=1e-30).fit(data)
    base = previous.predict(data, horizon=3)
    np.testing.assert_allclose(
        tuned.predict(data, horizon=3).prediction, base.prediction
    )
    assert not np.allclose(
        initial.predict(data, horizon=3).prediction, base.prediction
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_new_release_matches_explicit_weight_mask(weighted):
    """One older date is first published during this update."""
    parent = _recipe("deepar").fit(_panel(), **_FIELDS)
    data = pd.concat(
        [_series("a", 1, 18, "east"), _series("d", 3, 15)], ignore_index=True
    )
    late = (data.unique_id == "d") & (data.ds.dt.day == 10)
    data.loc[late, "available_at"] = pd.Timestamp("2026-01-14")
    data["quantity"] = data.y if weighted else 1
    data["eligible"] = data.quantity * (data.available_at > parent.cutoff)
    updated = parent.fine_tune(
        data, new_only=True, sample_weight="quantity" if weighted else None
    )
    manual = parent.fine_tune(data, sample_weight="eligible")
    actual = updated.future_frame(data, horizon=2).assign(
        price=9, known_at="2026-01-15"
    )

    def parameters(model):
        return model.predict_parameters(data, horizon=2, future=actual)

    pd.testing.assert_frame_equal(parameters(updated), parameters(manual))
    data.loc[late, "eligible"] = 0
    by_date = parent.fine_tune(data, sample_weight="eligible")
    assert not parameters(by_date).equals(parameters(updated))


def test_cutoff_and_validation():
    """Validation must be new even if the user opts to replay old labels."""
    data = _series("a", 1, 22)
    parent = _recipe(validation_windows=1).fit(data.head(16))
    earlier = data.head(12).assign(unique_id="replacement")
    child = parent.fine_tune(earlier)
    assert child.training.validation_mae == ()
    assert child.cutoff == parent.cutoff
    with pytest.raises(ValueError, match="training cutoff"):
        child.predict(earlier, horizon=1)
    with pytest.raises(ValueError, match="Validation origins"):
        parent.fine_tune(data.head(17), validation_windows=1)
    child = parent.fine_tune(
        data, new_only=True, validation_windows=1, epochs=3, patience=1
    )
    scores = child.training.validation_mae
    assert np.isfinite(scores).all()
    assert child.training.best_epoch == np.argmin(scores) + 1
    assert 2 <= child.training.epochs_run <= 3
    with pytest.raises(ValueError, match="new_only needs"):
        child.fine_tune(data, new_only=True)
    with pytest.raises(ValueError, match="positive training"):
        parent.fine_tune(data.head(18), new_only=True, validation_windows=1)


def test_invalid_input_contracts():
    """Frozen categories, time boundaries and recipe settings are enforced."""
    parent = _recipe().fit(_panel(), **_FIELDS)
    data = _series("new", 1, 18)
    with pytest.raises(ValueError, match="unknown category"):
        parent.fine_tune(data.assign(region="north"))
    with pytest.raises(ValueError, match="known_at"):
        parent.fine_tune(data.assign(known_at="2026-01-19"))
    with pytest.raises(ValueError, match="available_at"):
        parent.fine_tune(data.assign(available_at="2026-01-19"))
    with pytest.raises(ValueError, match="new_only"):
        parent.fine_tune(data, new_only="true")
    with pytest.raises(ValueError, match="learning_rate"):
        parent.fine_tune(data, learning_rate=np.nan)
    with pytest.raises(ValueError, match="epochs"):
        parent.fine_tune(data, epochs=0)
    with pytest.raises(ValueError, match="patience"):
        parent.fine_tune(data, patience=1)
