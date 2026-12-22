# SPDX-License-Identifier: SUL-1.0
"""Checks staggered updates under frozen global and local target transforms."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(key, start=0, stop=45):
    times = np.arange(start, stop)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(times, unit="D")
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": dates,
            "y": 10 + key * (times + 1) + np.sin(times + key),
            "available_at": dates,
            "promo": times % 3,
            "known_at": "2024-10-01",
        }
    )


def _fit(strategy="direct", known=False, global_transformer=None):
    model = forecast.regression(lags=(1, 3), windows=(3,), strategy=strategy)
    recipe = forecast.transform(
        model,
        differences=(1, 7),
        scale=True,
        log1p=global_transformer is None,
        global_transformer=global_transformer,
    )
    return forecast.fit_regression(
        pd.concat([_series(1), _series(2, 3), _series(3, 7)]),
        recipe,
        horizon=5 if strategy == "recursive" else [2, 5],
        known=["promo"] if known else [],
        fitted=True,
    )


def _expected(models):
    frame = pd.concat([model.predict() for model in models])
    return frame.sort_values(["unique_id", "ds"], ignore_index=True)


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_distinct_anchors_reunite_and_roundtrip(strategy, tmp_path):
    """Compare group joins and a reload with independent per-ID updates."""
    source = _fit(strategy)
    frozen = source.predict()
    stream = forecast.incremental_regression(source)
    independent = [source.subset([key]) for key in (1, 2, 3)]
    stream.update(
        pd.concat([_series(3, 45, 46), _series(1, 45, 48)]).iloc[::-1]
    )
    independent[0].update(_series(1, 45, 48))
    independent[2].update(_series(3, 45, 46))
    pd.testing.assert_frame_equal(stream.predict(), _expected(independent))
    pd.testing.assert_frame_equal(
        stream.predict(ids=[1]), independent[0].predict()
    )
    with pytest.raises(ValueError, match="common forecast origin"):
        stream.snapshot()
    stream.update(pd.concat([_series(3, 46, 48), _series(2, 45, 48)]))
    independent[1].update(_series(2, 45, 48))
    independent[2].update(_series(3, 46, 48))
    pd.testing.assert_frame_equal(stream.predict(), _expected(independent))
    pd.testing.assert_frame_equal(source.predict(), frozen)

    path = tmp_path / "reunited.falak"
    forecast.save_regression(stream.snapshot(), path)
    restored = forecast.load_regression(path)
    pd.testing.assert_frame_equal(restored.predict(), stream.predict())
    later = pd.concat([_series(key, 48, 50) for key in (1, 2, 3)])
    restored.update(later)
    stream.update(later)
    pd.testing.assert_frame_equal(stream.predict(), restored.predict())


def test_partial_transfer_preserves_global_fit():
    """A new ID gets local anchors but shares the original global transform."""
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    source = _fit(global_transformer=preprocessing.StandardScaler())
    stream = forecast.incremental_regression(source)
    stream.update(pd.concat([_series(key, 45, 47) for key in (1, 2, 3)]))
    stream.add(pd.concat([_series(4), _series(5, 5, 47)]))
    expected = source.transfer(_series(4))
    expected_later = source.transfer(_series(5, 5, 47))
    pd.testing.assert_frame_equal(
        stream.predict(ids=[4, 5]), _expected([expected, expected_later])
    )
    stream.update(_series(4, 45, 47))
    expected.update(_series(4, 45, 47))
    pd.testing.assert_frame_equal(
        stream.snapshot([4]).predict(), expected.predict()
    )
    with pytest.raises(ValueError, match="new series IDs"):
        stream.add(_series(4))
    with pytest.raises(ValueError, match="cannot precede"):
        stream.add(_series(6, 0, 44))


def test_release_cutoffs_are_per_id_and_batch_is_atomic():
    """Reject unreleased labels and future inputs for the earlier origin."""
    source = _fit(known=True)
    stream = forecast.incremental_regression(source)
    stream.update(_series(1, 45, 48))
    next_dates = stream.make_future_dataframe()
    future = next_dates.assign(known_at="2024-10-01", promo=1.0)
    frozen = stream.predict(future=future)
    start = source.origin
    assert start == stream.origins["2"]
    late = future.assign(known_at=start)
    stream.predict(future=late[late.unique_id == "1"], ids=[1])
    with pytest.raises(ValueError, match="known_at"):
        stream.predict(future=late)
    # A valid early group must roll back when the later group fails.
    end = stream.origins["1"] + pd.Timedelta(1, "D")
    rows = pd.concat(
        [_series(2, 45, 46), _series(1, 48, 49).assign(available_at=end)]
    )
    with pytest.raises(ValueError, match="available_at"):
        stream.update(rows)
    with pytest.raises(ValueError, match="consecutive"):
        stream.update(_series(3, 46, 48))
    # An unavailable initial level drops out of the differenced panel,
    # yet contributes to its estimates and must still block the transfer.
    extra = _series(5)
    extra.loc[0, "available_at"] = start
    with pytest.raises(ValueError, match="available_at"):
        stream.add(pd.concat([_series(4, 0, 46), extra]))
    pd.testing.assert_frame_equal(stream.predict(future=future), frozen)
    assert start == stream.origins["2"]
    with pytest.raises(ValueError, match="every fitted ID"):
        source.update(_series(1, 45, 46))


def test_mixed_arrival_keys_and_callbacks():
    """Future templates and callbacks obey each group's own dates."""
    source = _fit("recursive", known=True)
    stream = forecast.incremental_regression(source)
    stream.update(_series(2, 45, 48))
    dates = stream.make_future_dataframe(3, ids=[1, 2])
    missing = stream.get_missing_future(dates.iloc[::2], 3, ids=[1, 2])
    pd.testing.assert_frame_equal(
        missing, dates.iloc[1::2].reset_index(drop=True)
    )
    with pytest.raises(ValueError, match="No forecast for series 1"):
        stream.get_missing_future(dates, 3, ids=[2])
    seen = []

    def observe(features):
        seen.append(tuple(features.index.get_level_values("unique_id")))
        return features

    def adjust(predictions):
        return predictions + 0.1

    future = dates.assign(known_at="2024-10-01", promo=1.0)
    actual = stream.predict(
        3,
        ids=[1, 2],
        future=future,
        before_predict=observe,
        after_predict=adjust,
    )
    expected = []
    for key in ("1", "2"):
        model = source.subset([key])
        if key == "2":
            model.update(_series(2, 45, 48))
        expected.append(
            model.predict(
                3, future=future[future.unique_id == key], after_predict=adjust
            )
        )
    assert seen == [("1",)] * 3 + [("2",)] * 3
    pd.testing.assert_frame_equal(
        actual, pd.concat(expected, ignore_index=True)
    )
