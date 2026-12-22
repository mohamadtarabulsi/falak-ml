# SPDX-License-Identifier: SUL-1.0
"""Exercise direct neural fits across a fixed lead-time gap."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _history():
    dates = pd.date_range("2025-01-01", periods=22)
    values = np.arange(len(dates), dtype=float)
    return pd.DataFrame(
        {
            "unique_id": "s",
            "ds": dates,
            "y": values,
            "available_at": dates,
            "promo": values,
            "known_at": pd.Timestamp("2024-12-01"),
            "weather": -values,
            "priority": values + 1,
        }
    )


def _model(shift=2, **settings):
    return forecast.neural(
        context=4,
        block_size=2,
        output_chunk_shift=shift,
        epochs=1,
        calendar=False,
        **settings,
    )


def test_shifted_windows_skip_features_and_labels():
    data = _history()
    recipe = _model(validation_windows=1)
    roles = dict(known=["promo"], past=["weather"], sample_weight="priority")
    dataset = recipe.training_dataset(data, **roles)
    assert dataset.index.ds.tolist() == data.ds[6:17].tolist()
    sample = dataset[0]
    assert sample["target"].tolist() == [6, 7]
    assert sample["history"].tolist() == [0, 1, 2, 3]
    assert sample["future_features"][:, 0].tolist() == [6, 7]
    assert sample["past_features"][:, 0].tolist() == [0, 1, 2, 3]
    assert not sample["future_features"][:, 1:3].count_nonzero()
    assert (sample["weight"][0] / sample["weight"][1]).item() == pytest.approx(
        7 / 8
    )
    fitted = recipe.fit_from_dataset(dataset)
    assert fitted.training == recipe.fit(data, **roles).training
    with pytest.raises(ValueError, match="output_chunk_shift"):
        _model(shift=1, validation_windows=1).fit_from_dataset(dataset)


def test_validation_matches_forecast_issued_before_gap():
    """Train independently through day 18 and score days 21 and 22."""
    data = _history()
    kwargs = dict(known=["promo"], past=["weather"], sample_weight="priority")
    validation = _model(validation_windows=1).fit(data, **kwargs)
    prefix = data.iloc[:18]
    model = _model().fit(prefix, **kwargs)
    labels = data.iloc[20:]
    schedule = labels[["unique_id", "ds", "promo", "known_at"]]
    result = model.predict(prefix, horizon=2, future=schedule)
    errors = abs(result.prediction.to_numpy() - labels.y.to_numpy())
    score = np.average(errors, weights=labels.priority)
    assert validation.training.validation_mae == pytest.approx([score])
    data.loc[18:19, ["y", "promo", "priority", "weather"]] = 9e6
    again = _model(validation_windows=1).fit(data, **kwargs)
    assert again.training == validation.training


def test_shifted_release_boundary_for_each_window():
    data = _history()
    # The observation on day four appears on day five. Its use is first
    # allowed on day six, predicting days eight and nine.
    data.loc[3, "available_at"] = data.ds[4]
    recipe = _model()
    assert recipe.training_dataset(data).index.ds[0] == data.ds[7]
    # The promotion on day nine is still unknown at the day-six issue time.
    data.loc[8, "known_at"] = data.ds[5]
    dataset = recipe.training_dataset(data, known=["promo"])
    assert dataset.index.ds[0] == data.ds[8]
    recipe = _model(validation_windows=1)
    data.loc[21, "known_at"] = data.ds[18]
    with pytest.raises(ValueError, match="known_at"):
        recipe.fit(data, known=["promo"])
    data.loc[17, "available_at"] = data.ds[18]
    with pytest.raises(ValueError, match="timely history"):
        recipe.fit(data)


def test_shifted_quantile_inference_and_archive(tmp_path):
    data = _history()
    model = _model(likelihood="quantile").fit(data, known=["promo"])
    schedule = model.future_frame(data, horizon=2)
    assert schedule.ds.dt.day.tolist() == [25, 26]
    schedule["promo"] = [2.0, 1.0]
    schedule["known_at"] = data.ds.max()
    args = dict(horizon=2, future=schedule)
    result = model.predict_quantiles(data, **args)
    assert result.ds.dt.day.unique().tolist() == [25, 26]
    dataset = model.prediction_dataset(data, **args)
    path = tmp_path / "shift.npz"
    model.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe.output_chunk_shift == 2
    pd.testing.assert_frame_equal(
        loaded.predict_from_dataset(dataset, output="quantiles"), result
    )
    schedule["known_at"] = pd.Timestamp("2025-01-23")
    with pytest.raises(ValueError, match="known_at"):
        loaded.predict(data, **args)


def test_legacy_archive_defaults_to_no_shift(tmp_path):
    data = _history()
    model = _model(0).fit(data)
    path = tmp_path / "legacy.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    meta = json.loads(arrays["metadata"].item())
    del meta["recipe"]["output_chunk_shift"]
    arrays["metadata"] = json.dumps(meta)
    np.savez(path, **arrays)
    restored = forecast.load_neural(path)
    assert restored.recipe.output_chunk_shift == 0
    pd.testing.assert_frame_equal(
        restored.predict(data, horizon=3), model.predict(data, horizon=3)
    )


def test_reject_recursive_and_unaligned_use():
    data = _history()
    for invalid in (True, -1, 0.5, np.timedelta64(1, "D")):
        with pytest.raises(ValueError, match="output_chunk_shift"):
            _model(invalid)
    with pytest.raises(ValueError, match="roll_size"):
        _model(roll_size=1)
    recipe = _model()
    model = recipe.fit(data)
    with pytest.raises(ValueError, match="block_size"):
        model.predict(data, horizon=3)
    with pytest.raises(ValueError, match="roll_size"):
        model.with_roll_size(1)
    other = data.iloc[:-1].assign(unique_id="t")
    with pytest.raises(ValueError, match="common history end"):
        model.future_frame(pd.concat([data, other]), horizon=2)
    with pytest.raises(ValueError, match="output_chunk_shift"):
        forecast.Predictor(2).fit(data, {"neural": recipe}, windows=2)
    with pytest.raises(ValueError, match="output_chunk_shift"):
        forecast.predict_staggered(data, model=recipe, horizon=2)
    for candidate in (recipe, model):
        with pytest.raises(ValueError, match="shift"):
            forecast.run(data, {"neural": candidate}, horizon=2, windows=1)
