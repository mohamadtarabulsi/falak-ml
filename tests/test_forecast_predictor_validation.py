# SPDX-License-Identifier: SUL-1.0
"""Checks managed rolling selection on explicit or automatic windows."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _panel(length=30):
    """Builds a daily series with immediate publication."""
    dates = pd.date_range("2025-01-01", periods=length)
    return pd.DataFrame(
        {
            "unique_id": "item",
            "ds": dates,
            "y": np.arange(length, dtype=float),
            "available_at": dates,
        }
    )


def _models():
    return {"ridge": forecast.regression(lags=(1,), windows=(), ewm=())}


def test_validation_suffix_matches_manual_schedule_and_full_fit(tmp_path):
    """The suffix sets the first origin and calibration consumes its tail."""
    data = _panel()
    data.loc[19, "available_at"] = data.ds[20]
    options = dict(calibration_windows=1, validation_refit=2)
    train = data.iloc[:20]
    held = data.iloc[20:].sample(frac=1, random_state=42)
    path = tmp_path / "held.csv"
    held.to_csv(path, index=False)
    actual = forecast.Predictor(2).fit(
        train, _models(), tuning_data=path, step=3, **options
    )
    manual = forecast.Predictor(2).fit(
        data, _models(), cutoffs=pd.DatetimeIndex(data.ds[20:27:3]), **options
    )
    evidence = actual.validation_predictions()
    assert set(evidence.origin) == set(data.ds[20:27:3])
    assert evidence.loc[evidence.origin == data.ds[20], "bridge"].eq(1).all()
    pd.testing.assert_frame_equal(evidence, manual.validation_predictions())
    pd.testing.assert_frame_equal(
        actual.calibration_predictions(), manual.calibration_predictions()
    )
    pd.testing.assert_frame_equal(actual.predict(), manual.predict())
    destination = tmp_path / "predictor.falak"
    actual.save(destination)
    restored = forecast.Predictor.load(destination)
    pd.testing.assert_frame_equal(evidence, restored.validation_predictions())
    pd.testing.assert_frame_equal(actual.predict(), restored.predict())


def test_delayed_training_values_and_calibration_do_not_leak():
    """An out-of-order release blocks the remaining training suffix."""
    data = _panel()
    data.loc[17, "available_at"] = data.ds[20]

    def fit():
        return forecast.Predictor(2).fit(
            data[:20], _models(), tuning_data=data[20:], calibration_windows=1
        )

    before = fit()
    data.loc[28:, "y"] += 1000
    changed = fit()
    baseline = before.validation_predictions()
    pd.testing.assert_frame_equal(baseline, changed.validation_predictions())
    assert not changed.predict().equals(before.predict())
    data.loc[17:19, "y"] -= 1000
    altered = fit().validation_predictions()
    first = baseline.origin == data.ds[20]
    pd.testing.assert_frame_equal(baseline[first], altered[first])
    assert baseline.loc[first, "bridge"].eq(3).all()
    assert not baseline.prediction.equals(altered.prediction)


def test_ragged_suffix_and_presets_with_known_features():
    """Static and known features keep their declared roles across the split."""
    data = _panel()
    data["group"] = "red"
    data["sale"] = np.arange(len(data)) % 3
    data["known_at"] = "2024-12-31"
    panel = pd.concat(
        [data, data[3:].assign(unique_id="other", group="blue")],
        ignore_index=True,
    )
    split = panel.ds < data.ds[20]
    predictor = forecast.Predictor(2, known=("sale",), categorical=("group",))
    options = dict(tuning_data=panel[~split], preset="fast", step=4)
    expected = predictor.candidates(
        panel, cutoffs=pd.DatetimeIndex(data.ds[20:29:4]), preset="fast"
    )
    assert (
        predictor.candidates(panel[split], **options).keys() == expected.keys()
    )
    rows = predictor.fit(panel[split], **options).validation_predictions()
    assert set(rows.origin) == set(data.ds[20:29:4])
    assert set(rows.unique_id) == {"item", "other"}
    with pytest.raises(ValueError, match="Static features"):
        predictor.fit(
            panel[split],
            _models(),
            tuning_data=panel[~split].assign(group="red"),
        )
    with pytest.raises(ValueError, match="known_at"):
        predictor.fit(
            panel[split],
            _models(),
            tuning_data=panel[~split].assign(known_at=data.ds[20]),
        )


@pytest.mark.parametrize("length,count", [(30, 5), (10, 3), (5, 1)])
def test_automatic_windows(length, count):
    """Automatic scheduling caps validation and falls back on short inputs."""
    data = _panel(length)
    models = {"last": forecast.model("naive")}
    automatic = forecast.Predictor(2).fit(data, models, windows="auto")
    manual = forecast.Predictor(2).fit(data, models, windows=count)
    pd.testing.assert_frame_equal(
        automatic.validation_predictions(), manual.validation_predictions()
    )


def test_automatic_windows_respect_delays_and_calibration():
    """The shortest released series determines the common schedule."""
    data = _panel(16)
    shorter = data[4:].assign(unique_id="short")
    shorter.loc[7, "available_at"] = data.ds[9]
    panel = pd.concat([data, shorter], ignore_index=True)
    fitted = forecast.Predictor(2).fit(
        panel, _models(), windows="auto", step=1, calibration_windows=1
    )
    assert set(fitted.validation_predictions().origin) == set(data.ds[10:13])
    assert set(fitted.calibration_predictions().origin) == {data.ds[14]}


def test_tune_predictor_uses_supplied_suffix():
    """Optimization and the selected recipe share the same rolling evidence."""
    data = _panel(80)
    template = forecast.Predictor(2)
    search = forecast.auto_search("ridge", differences=False)
    result = forecast.tune_predictor(
        data[:70],
        template,
        tuning_data=data[70:],
        suggest=search,
        trials=1,
        seed=4,
        step=3,
    )
    manual = template.fit(
        data,
        {result.best_model: search.replay(result.best_params)},
        cutoffs=pd.DatetimeIndex(data.ds[70:79:3]),
    )
    pd.testing.assert_frame_equal(
        manual.validation_predictions(),
        result.predictor.validation_predictions(),
    )
    pd.testing.assert_frame_equal(manual.predict(), result.predictor.predict())


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda data: data[19:], "after training"),
        (lambda data: data[21:], "contiguous"),
        (lambda data: data[20:21], "complete tuning_data"),
        (lambda data: data[20:].assign(unique_id="missing"), "same IDs"),
    ],
)
def test_invalid_splits(change, message):
    """Overlaps, gaps and unmatched series cannot enter selection."""
    data = _panel()
    with pytest.raises(ValueError, match=message):
        forecast.Predictor(2).fit(data[:20], tuning_data=change(data))


def test_incompatible_windows_and_insufficient_history():
    """Explicit dates, automatic counts and suffixes are mutually exclusive."""
    data = _panel()
    predictor = forecast.Predictor(2)
    with pytest.raises(ValueError, match="tuning_data"):
        predictor.fit(data[:20], tuning_data=data[20:], windows="auto")
    with pytest.raises(ValueError, match="cutoffs"):
        predictor.candidates(data, windows="auto", cutoffs=[data.ds[20]])
    with pytest.raises(ValueError, match="Insufficient released"):
        predictor.fit(data[:2], windows="auto")
    with pytest.raises(ValueError, match="complete tuning_data"):
        predictor.fit(data[:27], tuning_data=data[27:], calibration_windows=1)
