# SPDX-License-Identifier: SUL-1.0
"""Checks Venn–Abers probabilities against the isotonic min-max formula."""

import decimal
import itertools

import pytest

from falak_ml.conformal import bands
from falak_ml.conformal import pipeline
from falak_ml.conformal import venn_abers


def _reference(
    scores: tuple[int, ...],
    labels: tuple[int, ...],
    query: int,
    label: int,
) -> decimal.Decimal:
    augmented = tuple(zip((*scores, query), (*labels, label), strict=True))
    positions = sorted({*scores, query})

    def average(lower: int, upper: int) -> decimal.Decimal:
        """Computes the empirical positive fraction on an interval."""
        selected = [
            outcome for score, outcome in augmented if lower <= score <= upper
        ]
        return decimal.Decimal(sum(selected)) / len(selected)

    return max(
        min(average(left, right) for right in positions if right >= query)
        for left in positions
        if left <= query
    )


@pytest.mark.parametrize("max_grid", (0, 10))
def test_probability_pair(max_grid: int) -> None:
    """Every tied, intermediate and extreme query matches the exact fit.

    Args:
        max_grid: Limit selecting precomputed or on-demand intervals.
    """
    scores = (4, 2, 0, 2)
    model = venn_abers.VennAbersCalibrator(max_grid=max_grid)
    for labels in itertools.product((0, 1), repeat=4):
        model.fit(scores, labels)
        assert model.n_calibration == 4
        for query in range(-1, 6):
            lower, upper, merged = model.predict_interval(query)
            assert lower == _reference(scores, labels, query, 0)
            assert upper == _reference(scores, labels, query, 1)
            assert 0 <= lower <= merged <= upper <= 1
            assert merged == upper / (1 - lower + upper)


def test_fractional_outcome_and_invalid_scores() -> None:
    """Fractional labels must never be truncated into the negative class."""
    model = venn_abers.VennAbersCalibrator()
    with pytest.raises(RuntimeError):
        model.predict_interval(0)
    for label in (0.1, True, 2):
        with pytest.raises(ValueError):
            model.fit([0], [label])
    with pytest.raises(ValueError):
        model.fit([1], [])
    with pytest.raises(ValueError):
        model.fit(["NaN"], [1])
    assert not model.fitted


def test_registry_is_explicit_and_groups_fall_back() -> None:
    """A sparse group falls back only to its own fit's pooled sample."""
    fit = bands.fit_band([1, 1, 1], [1, 1, 0], ["a", "a", "b"], min_bin_rows=2)
    other = bands.fit_band([1], [0], ["a"])
    assert bands.resolve("first", registry={"first": fit}) is fit
    assert bands.resolve("first", registry={"first": other}) is other
    with pytest.raises(KeyError):
        bands.resolve("missing", registry={})
    assert set(fit.by_bin) == {"a"}
    assert fit.interval(1, "a")[1] == 1
    assert fit.interval(1, "b") == fit.pooled.predict_interval(1)
    assert fit.interval(1, "other")[1] == decimal.Decimal(".75")


def test_class_set_not_probability_band_drives_feedback() -> None:
    """A hit is set membership even with an estimate outside the band."""
    model = pipeline.ConformalPipeline()
    model.fit([0.2] * 9, [0] * 9)
    predictions = model.predict([0.2, 0.5, 0.8])
    assert len(predictions) == 3
    negative, uncertain, positive = (
        predictions[0],
        predictions[1],
        predictions[2],
    )
    assert negative.predicted_set == {0}
    assert not uncertain.predicted_set
    assert positive.predicted_set == {1}
    assert negative.point_estimate > negative.upper
    assert model.update(1, negative) == decimal.Decimal(".0955")
    assert model.predict([0.2])[0].predicted_set == {0, 1}
    assert model.update_batch([0, 1], [negative, positive]) == decimal.Decimal(
        ".096"
    )
    assert model.controller.n_updates == 2
    model.fit([0.1], [0])
    assert model.controller.n_updates == 0
    assert model.predict([0.8])[0].predicted_set == {0, 1}


def test_pipeline_validation() -> None:
    """Invalid inputs cannot mutate active feedback state."""
    model = pipeline.ConformalPipeline()
    with pytest.raises(RuntimeError):
        model.predict([0.5])
    with pytest.raises(ValueError):
        model.fit([1.1], [0])
    model.fit([0.2], [1])
    with pytest.raises(ValueError):
        model.update_batch([1, 1], model.predict([0.5]))
    assert model.controller.n_updates == 0
