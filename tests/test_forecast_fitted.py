# SPDX-License-Identifier: SUL-1.0
"""Cross-checks forecasts from uneven histories and delayed observations."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast


def _panel(lengths=(12, 7, 9), end="2024-03-31", freq="D"):
    """Constructs independent, non-linear series sorted by ID and time."""
    rng = np.random.default_rng(17)
    parts = [
        pd.DataFrame(
            {
                "unique_id": str(index),
                "ds": pd.date_range(end=end, periods=n, freq=freq),
                "y": rng.normal(index * 10, 2, size=n),
                "size": index + 3,
                "weather": rng.uniform(1, 2, size=n),
                "promotion": rng.uniform(2, 3, size=n),
                "known_at": pd.Timestamp("2023-01-01"),
            }
        )
        for index, n in enumerate(lengths)
    ]
    return pd.concat(parts, ignore_index=True)


def _ridge(**kwargs):
    return forecast.regression(
        linear_model.Ridge(),
        lags=(1, 2),
        windows=(),
        ewm=(),
        scale=False,
        calendar=False,
        **kwargs,
    )


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
@pytest.mark.parametrize("freq", ["D", "h", "W-SUN", "ME"])
def test_matches_balanced_forecasts(strategy, freq):
    data = _panel((18, 18), freq=freq)
    model = forecast.regression(strategy=strategy)
    result = forecast.fit_regression(
        data, model, horizon=3, freq=freq
    ).predict()
    expected = forecast.predict(data, {"m": model}, horizon=3, freq=freq)
    np.testing.assert_allclose(
        result["prediction"],
        expected.sort_values(["unique_id", "ds"])["prediction"],
    )


@pytest.mark.parametrize("lead", [1, 2, 4])
def test_nonrectangular_training_against_explicit_windows(lead):
    data = _panel((12, 2, 7, 12))
    fitted = forecast.fit_regression(
        data.sample(frac=1, random_state=3),
        _ridge(strategy="direct"),
        horizon=4,
        known=["promotion"],
        static=["size"],
        past=["weather"],
    )
    assert fitted.training_rows == (25, 22, 19, 16)
    assert fitted.origin == pd.Timestamp("2024-04-01")
    future = fitted.make_future_dataframe(lead).assign(
        promotion=4.0, known_at="2023-12-12"
    )
    result = fitted.predict(lead, future=future.iloc[::-1])
    rows, targets, features, references = [], [], [], []
    for _, series in data.groupby("unique_id"):
        records = list(series.itertuples())
        for index in range(1, len(records) - lead):
            row = records[index]
            target = records[index + lead]
            rows.append(
                [
                    row.y,
                    records[index - 1].y,
                    row.weather,
                    row.size,
                    target.promotion,
                ]
            )
            targets.append(target.y)
        last = records[-1]
        features.append([last.y, records[-2].y, last.weather, last.size, 4.0])
        references.append(last.y)
    expected = linear_model.Ridge().fit(rows, targets).predict(features)
    np.testing.assert_allclose(
        result["prediction"].iloc[lead - 1 :: lead], expected
    )
    np.testing.assert_array_equal(
        result["reference"], np.repeat(references, lead)
    )


def test_recursive_reuse_and_batch_updates_match_incremental():
    data = _panel()
    batch = forecast.fit_regression(data)
    incremental = forecast.fit_regression(data)
    baseline = batch.predict(6)
    pd.testing.assert_frame_equal(baseline, batch.predict(6))
    updates = _panel((3, 3, 3), end="2024-04-03")
    for _, frame in updates.groupby("ds"):
        incremental.update(frame)
    assert batch.update(updates) is batch
    assert batch.origin == pd.Timestamp("2024-04-04")
    pd.testing.assert_frame_equal(incremental.predict(4), batch.predict(4))
    np.testing.assert_array_equal(
        batch.predict()["reference"], updates["y"].iloc[2::3]
    )


def test_release_clock_excludes_unavailable_training_windows():
    data = _panel((9,))
    data["available_at"] = data["ds"]
    data.loc[2, "available_at"] = data.loc[4, "ds"]
    data.loc[7, "known_at"] = data.loc[6, "ds"]
    fitted = forecast.fit_regression(
        data, _ridge(strategy="direct"), horizon=2, known=["promotion"]
    )
    # Of seven one-step rows, origins 3 and 4 are missing the observation
    # at index 2. Lead two also loses target 7, announced at its origin.
    assert fitted.training_rows == (5, 3)


def test_partial_future_and_invalid_features():
    fitted = forecast.fit_regression(_panel(), known=["promotion"], horizon=2)
    keys = fitted.make_future_dataframe()
    pd.testing.assert_frame_equal(
        fitted.get_missing_future(keys[:2]), keys[2:].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(fitted.get_missing_future(keys[:0]), keys)
    assert fitted.get_missing_future(keys).empty
    with pytest.raises(ValueError, match="future"):
        fitted.predict()
    future = keys.assign(known_at="2024-03-30", promotion=4)
    for frame in (
        future.iloc[1:],
        future.assign(y=0.0),
        future.assign(known_at=fitted.origin),
        future.assign(promotion=np.nan),
        pd.concat([future, future]),
    ):
        with pytest.raises(ValueError):
            fitted.predict(future=frame)
    for frame in (keys.assign(ds="2020-01-01"), pd.concat([keys, keys])):
        with pytest.raises(ValueError):
            fitted.get_missing_future(frame)


def test_rejected_updates_do_not_mutate_context():
    fitted = forecast.fit_regression(_panel(), static=["size"])
    before = fitted.predict()
    valid = _panel((1, 1, 1), end="2024-04-01")
    for invalid in (
        valid.assign(size=0),
        valid.assign(ds="2024-04-03"),
        valid.iloc[1:],
        valid.assign(y=np.nan),
        valid.assign(available_at="2024-04-02"),
    ):
        with pytest.raises(ValueError):
            fitted.update(invalid)
        pd.testing.assert_frame_equal(before, fitted.predict())


def test_validation_rejects_gaps_and_inconsistent_schema():
    data = _panel()
    for frame in (
        data.drop(3),
        data.drop(11),
        data.assign(y=np.nan),
        data.assign(available_at="2024-04-01"),
        data.assign(available_at="2024-02-01"),
        pd.concat([data, data.iloc[[2]]]),
    ):
        with pytest.raises(ValueError):
            forecast.fit_regression(frame)
    with pytest.raises(ValueError, match="known_at"):
        forecast.fit_regression(
            data.assign(known_at="2024-04-01"), known=["size"]
        )
    with pytest.raises(ValueError, match="constant"):
        forecast.fit_regression(data, static=["weather"])
    with pytest.raises(ValueError, match="distinct"):
        forecast.fit_regression(data, past=["size"], static=["size"])
    with pytest.raises(TypeError):
        forecast.fit_regression(data, known="promotion")
    with pytest.raises(TypeError):
        forecast.fit_regression(data, model="ridge")


def test_short_histories_and_invalid_horizons():
    data = _panel()
    with pytest.raises(ValueError, match="at least"):
        forecast.fit_regression(_panel((10, 6)))
    with pytest.raises(ValueError, match="lead 2"):
        forecast.fit_regression(
            _panel((7, 8)), forecast.regression(strategy="direct"), horizon=2
        )
    with pytest.raises(ValueError, match="past"):
        forecast.fit_regression(data, past=["weather"], horizon=2)
    with pytest.raises(ValueError, match="past"):
        forecast.fit_regression(data, past=["weather"]).predict(2)
    with pytest.raises(ValueError, match="leads"):
        forecast.fit_regression(data, _ridge(strategy="direct")).predict(2)
