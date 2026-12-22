# SPDX-License-Identifier: SUL-1.0
"""Exercise weighted external windows across train and validation splits."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _rows():
    return pd.DataFrame(
        {
            "unique_id": "west",
            "ds": pd.date_range("2026-01-01", periods=10),
            "y": [1.0, 6.0, 1.0, 4.0, 3.0, 8.0, 2.0, 4.0, 2.0, 7.0],
            "mass": [1.0, 1.0, 1.0, 0.0, 0.0, 2.0, 4.0, 6.0, 0.0, 3.0],
        }
    )


def _recipe(**kwargs):
    return forecast.neural(
        context=3,
        block_size=2,
        calendar=False,
        batch_size=2,
        epochs=2,
        **kwargs,
    )


@pytest.mark.parametrize("shift", [0, 1])
def test_external_weight_equivalence(shift):
    """Skip zero-mass starts and match overlapping label weights per lead."""
    model = _recipe(validation_windows=1, output_chunk_shift=shift)
    rows = _rows()
    first = 5 + shift
    train = [rows.iloc[i : i + first] for i in range(4 - 2 * shift)]
    held = [rows.iloc[-first:].rename(columns={"mass": "importance"})]
    fitted = forecast.fit_from_store(
        model,
        train,
        validation=held,
        sample_weight="mass",
        validation_weight="importance",
    )
    expected = model.fit(rows, sample_weight="mass")
    np.testing.assert_allclose(
        fitted.training.validation_mae, expected.training.validation_mae
    )
    pd.testing.assert_frame_equal(
        fitted.predict(rows, horizon=2), expected.predict(rows, horizon=2)
    )


def test_validation_only():
    """A zero on the last label makes the other error the monitored MAE."""
    model = dataclasses.replace(_recipe(validation_windows=1), epochs=1)
    rows = _rows()
    fitted = forecast.fit_from_store(
        model,
        [rows.iloc[:5]],
        validation=[rows.iloc[-5:].assign(mass=[0, 0, 0, 1, 0])],
        validation_weight="mass",
    )
    expected = dataclasses.replace(model, validation_windows=0).fit(
        rows.iloc[:5]
    )
    pred = expected.predict(rows.iloc[:8], horizon=2)["prediction"].iat[0]
    assert fitted.training.validation_mae[0] == pytest.approx(
        abs(rows.y.iat[8] - pred)
    )


def test_resume_rejects_weight_mutations(tmp_path):
    """Both sets of weights affect training state and model selection."""
    model = _recipe(validation_windows=1)
    rows = _rows()
    options = dict(
        sample_weight="mass",
        validation_weight="mass",
        checkpoint=tmp_path / "training.npz",
    )
    train = [rows.iloc[2:7]]
    validation = [rows.iloc[-5:]]
    forecast.fit_from_store(
        dataclasses.replace(model, epochs=1),
        train,
        validation=validation,
        **options,
    )
    for index in (5, 9):
        changed = rows.copy()
        changed.loc[index, "mass"] += 1
        with pytest.raises(ValueError):
            forecast.fit_from_store(
                model,
                [changed.iloc[2:7]],
                validation=[changed.iloc[-5:]],
                resume=True,
                **options,
            )


def test_weight_safeguards():
    """Require separate, finite, nonnegative weights and valid denominators."""
    rows = _rows()
    model = _recipe()
    train = rows.iloc[1:6]
    with pytest.raises(ValueError, match="requires a validation"):
        forecast.fit_from_store(model, [train], validation_weight="mass")
    for name in ("y", "unavailable", False):
        with pytest.raises(ValueError, match="separate weight"):
            forecast.fit_from_store(model, [train], sample_weight=name)
    with pytest.raises(ValueError, match="separate weight"):
        forecast.fit_from_store(
            model, [train], past=["mass"], sample_weight="mass"
        )
    for value in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            forecast.fit_from_store(
                model, [train.assign(mass=value)], sample_weight="mass"
            )
    with pytest.raises(ValueError, match="positive training"):
        forecast.fit_from_store(model, [rows.iloc[:5]], sample_weight="mass")
    with pytest.raises(ValueError, match="positive validation"):
        forecast.fit_from_store(
            _recipe(validation_windows=1),
            [train],
            validation=[rows.iloc[-5:].assign(mass=0.0)],
            validation_weight="mass",
        )
    with pytest.raises(ValueError, match="overlapping target weights"):
        forecast.fit_from_store(
            model, [train, rows.iloc[2:7].assign(mass=3)], sample_weight="mass"
        )
