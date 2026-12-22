# SPDX-License-Identifier: SUL-1.0
"""Verify released tensor windows, selection and reusable inference grids."""

import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")


def _frame(size=15, ids=("north", "west")):
    values = np.arange(size * len(ids))
    return pd.DataFrame(
        {
            "unique_id": np.repeat(ids, size),
            "ds": list(pd.date_range("2025", periods=size)) * len(ids),
            "y": values.astype(float),
            "weather": -values,
            "promo": values % 2,
            "known_at": pd.Timestamp("2024-12-01"),
            "priority": values + 1,
            "region": np.repeat(np.arange(len(ids)), size),
        }
    )


def _recipe(**options):
    return forecast.neural(
        context=3, block_size=2, calendar=False, batch_size=4, **options
    )


_ROLES = {
    "known": ["promo"],
    "past": ["weather"],
    "categorical": ["region"],
    "sample_weight": "priority",
}


def test_dataset_matches_weighted_panel_fit_with_validation():
    """Padding, held-out blocks and past-only features stay out of targets."""
    recipe = _recipe(epochs=2, validation_windows=2, stride=2)
    data = _frame().drop([0, 1, 2]).sample(frac=1, random_state=0)
    dataset = recipe.training_dataset(data, **_ROLES)
    assert dataset.index.ds.dt.day.tolist() == [8, 10, 4, 6, 8, 10]
    sample = dataset[0]
    assert sample["target"].tolist() == [7, 8]
    assert sample["history"].tolist() == [4, 5, 6]
    assert sample["past_features"][:, 2].tolist() == [1, 1, 1]
    assert sample["future_features"][:, 1:3].count_nonzero() == 0
    assert sample["future_features"][:, 0].tolist() == [1, 0]
    assert sample["future_features"][:, 3].tolist() == [1, 1]
    loader = torch.utils.data.DataLoader(dataset, batch_size=3)
    batches = list(loader)
    assert [len(batch["target"]) for batch in batches] == [3, 3]
    weights = torch.cat([batch["weight"] for batch in batches])
    assert weights.mean().item() == pytest.approx(1.0)

    sample["target"].zero_()
    sample["weight"].zero_()
    keys = dataset.index
    keys.iloc[0] = ["east", pd.Timestamp("1999")]
    assert dataset[0]["target"].tolist() == [7, 8]
    assert dataset.index.iloc[0].unique_id == "north"
    regular = recipe.fit(data, **_ROLES)
    trained = recipe.fit_from_dataset(dataset)
    assert trained.training == regular.training
    assert trained.cutoff == regular.cutoff
    assert trained.fields == regular.fields
    assert len(trained.training.validation_mae) == 2


def test_dataset_filters_unreleased_windows_and_validates_selection():
    """Check availability across the entire prefix and every future lead."""
    frame = _frame(10, ("a",))
    frame["available_at"] = frame.ds
    # The row on day 2 is released on day 5. Day 6 is the first valid origin.
    frame.loc[1, "available_at"] = frame.ds.iloc[4]
    # This feature is available on day 8, excluding starts on days 7 and 8.
    frame.loc[7, "known_at"] = frame.ds.iloc[7]
    recipe = _recipe(epochs=1)
    dataset = recipe.training_dataset(frame, known=["promo"])
    assert dataset.index.ds.dt.day.tolist() == [6, 9]
    assert dataset.select([1]).index.ds.dt.day.tolist() == [9]
    assert dataset.select([1, 0]) is dataset
    with pytest.raises(TypeError, match="integer"):
        _ = dataset[True]
    with pytest.raises(IndexError):
        _ = dataset[len(dataset)]
    for invalid in (None, [], [1, 1], [1.0], [-1], [2], [True]):
        with pytest.raises(ValueError, match="positions"):
            dataset.select(invalid)
    with pytest.raises(ValueError, match="No training windows"):
        recipe.training_dataset(
            frame.assign(known_at=frame.ds), known=["promo"]
        )


def test_subset_changes_training_and_checkpoint_identity(
    tmp_path: pathlib.Path,
):
    """Allow a longer run on the same starts, rejecting any changed starts."""
    path = tmp_path / "train.npz"
    recipe = _recipe(epochs=1)
    data = _frame()
    dataset = recipe.training_dataset(data, sample_weight="priority")
    selected = dataset.select([0, 3, 4])
    assert len(selected) == 3
    weights = torch.stack([selected[i]["weight"] for i in range(3)])
    assert weights.mean().item() == pytest.approx(1.0)
    trained = recipe.fit_from_dataset(selected, checkpoint=path)
    assert trained.training != recipe.fit_from_dataset(dataset).training
    assert trained.cutoff == data.ds.max() + np.timedelta64(
        1, "D"
    ) - pd.Timedelta(1, "ns")
    longer = _recipe(epochs=2)
    with pytest.raises(ValueError, match="Changed: .* training windows"):
        longer.fit_from_dataset(
            dataset.select([1, 3, 4]), checkpoint=path, resume=True
        )
    resumed = longer.fit_from_dataset(selected, checkpoint=path, resume=True)
    assert resumed.training == longer.fit_from_dataset(selected).training
    with pytest.raises(ValueError, match="context"):
        forecast.neural(context=5).fit_from_dataset(dataset)
    with pytest.raises(TypeError, match="training_dataset"):
        recipe.fit_from_dataset(data)


@pytest.mark.parametrize(
    "family, output, method",
    [
        (None, "point", "predict"),
        ("gaussian", "parameters", "predict_parameters"),
        ("quantile", "quantiles", "predict_quantiles"),
    ],
)
def test_reuse_prepared_inference_on_unequal_series(
    family, output, method, tmp_path: pathlib.Path
):
    """A smaller batch and a bridge preserve predictions."""
    data = _frame(ids=("a", "b", "c")).drop([13, 14])
    recipe = _recipe(epochs=1, likelihood=family)
    fitted = recipe.fit_from_dataset(recipe.training_dataset(data, **_ROLES))
    future = fitted.future_frame(data, horizon=3)
    future["promo"] = 1.0
    future["known_at"] = pd.Timestamp("2025-01-15")
    args = {"horizon": 3, "future": future}
    dataset = fitted.prediction_dataset(data, **args)
    assert len(dataset) == 3
    assert len(dataset.index) == 9
    assert dataset.index.ds.min() == pd.Timestamp("2025-01-16")
    expected = getattr(fitted, method)(data, **args)
    path = tmp_path / "trained.npz"
    fitted.save(path)
    loaded = forecast.load_neural(path)
    actual = loaded.predict_from_dataset(dataset, batch_size=1, output=output)
    pd.testing.assert_frame_equal(actual, expected, atol=1e-5, rtol=1e-5)
    future.loc[0, "known_at"] = dataset.index.ds.min()
    with pytest.raises(ValueError, match="known_at"):
        fitted.prediction_dataset(data, **args)


def test_reuse_checks_schema_origin_and_output():
    """Prepared tensors cannot bypass model boundaries or likelihood checks."""
    frame = _frame()
    recipe = _recipe(epochs=1)
    fitted = recipe.fit(frame)
    dataset = fitted.prediction_dataset(frame, horizon=2)
    other = _recipe(architecture="lstm", epochs=1).fit(frame)
    pd.testing.assert_frame_equal(
        other.predict_from_dataset(dataset), other.predict(frame, horizon=2)
    )
    with pytest.raises(ValueError, match="cutoff"):
        recipe.fit(_frame(16)).predict_from_dataset(dataset)
    with pytest.raises(ValueError, match="Incompatible"):
        recipe.fit(frame, past=["weather"]).predict_from_dataset(dataset)
    with pytest.raises(ValueError, match="batch_size"):
        fitted.predict_from_dataset(dataset, batch_size=False)
    for invalid in ("parameters", "quantiles", "unknown"):
        with pytest.raises(ValueError):
            fitted.predict_from_dataset(dataset, output=invalid)
    with pytest.raises(TypeError, match="prediction_dataset"):
        fitted.predict_from_dataset(frame)
