# SPDX-License-Identifier: SUL-1.0
"""Compares mixed-arrival updates against independent per-series forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.partial_updates import incremental_regression


def _series(key, first=0, stop=24):
    days = np.arange(first, stop)
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D"),
            "y": np.sin(days + key) + key,
            "sensor": days * key,
            "region": key % 2,
            "size": key + 1,
        }
    )


def _data():
    return pd.concat([_series(i) for i in (1, 2, 3)], ignore_index=True)


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_staggered_updates_match_independent_state(strategy):
    """Exercise every feature block and a merge after the slower ID arrives."""
    model = forecast.regression(strategy=strategy)
    source = forecast.fit_regression(
        _data(),
        model,
        horizon=3,
        past=[] if strategy == "recursive" else ["sensor"],
        static=["size"],
        categorical=["region"],
    )
    original = source.predict()
    partial = incremental_regression(source)
    updates = pd.concat([_series(1, 24, 26), _series(3, 24, 25)])
    assert partial.update(updates.iloc[::-1]) is partial
    assert partial.origins == {
        "1": pd.Timestamp("2025-01-27"),
        "2": pd.Timestamp("2025-01-25"),
        "3": pd.Timestamp("2025-01-26"),
    }
    independent = []
    for key, stop in [(1, 26), (2, 24), (3, 25)]:
        local = source.subset([key])
        if stop > 24:
            local.update(_series(key, 24, stop))
        independent.append(local.predict())
    pd.testing.assert_frame_equal(
        partial.predict(), pd.concat(independent, ignore_index=True)
    )
    pd.testing.assert_frame_equal(
        partial.predict(ids=[2]), source.subset([2]).predict()
    )
    with pytest.raises(ValueError, match="common forecast origin"):
        partial.snapshot()
    partial.update(pd.concat([_series(3, 25, 26), _series(2, 24, 26)]))
    pd.testing.assert_frame_equal(source.predict(), original)
    source.update(pd.concat([_series(i, 24, 26) for i in (1, 2, 3)]))
    pd.testing.assert_frame_equal(partial.predict(), source.predict())
    pd.testing.assert_frame_equal(
        partial.snapshot().predict(), source.predict()
    )


def test_only_released_features_per_origin():
    """The shorter history must reject covariates known to the longer one."""

    def promo(frame):
        return frame.assign(promo=1.0, known_at="2024-06-01")

    source = forecast.fit_regression(promo(_data()), known=["promo"])
    stream = incremental_regression(source).update(promo(_series(1, 24, 26)))
    future = promo(stream.make_future_dataframe(2))
    future.loc[future.unique_id == "1", "known_at"] = "2025-01-25"
    predictions = stream.predict(2, future=future)
    assert len(predictions) == 6
    only = stream.make_future_dataframe(2, ids=[1])
    pd.testing.assert_frame_equal(
        only, predictions.iloc[:2][["unique_id", "ds"]]
    )
    with pytest.raises(ValueError, match="exactly the selected IDs"):
        stream.predict(2, future=future, ids=[2])
    with pytest.raises(ValueError, match="known_at"):
        stream.predict(2, future=future.assign(known_at="2025-01-25"))


def test_transfer_keeps_training_cutoff_and_reserved_ids(tmp_path):
    source = forecast.fit_regression(_data())
    stream = incremental_regression(source.subset([1, 2]))
    stream.update(pd.concat([_series(i, 24, 27) for i in (1, 2)]))
    added = pd.concat([_series(4, 4, 24), _series(5, 4, 26)])
    assert stream.add(added) is stream
    for key, stop in [(4, 24), (5, 26)]:
        expected = source.transfer(_series(key, 4, stop)).predict()
        pd.testing.assert_frame_equal(stream.predict(ids=[key]), expected)
    path = tmp_path / "snapshot.falak"
    forecast.save_regression(stream.snapshot([4]), path)
    saved = forecast.load_regression(path)
    pd.testing.assert_frame_equal(saved.predict(), stream.predict(ids=[4]))
    with pytest.raises(ValueError, match="new series IDs"):
        saved.transfer(_series(5, 4, 26))
    for key in (1, 3, 4, 5):
        with pytest.raises(ValueError, match="new series IDs"):
            stream.add(_series(key))
    original = stream.predict()
    with pytest.raises(ValueError, match="cannot precede"):
        stream.add(pd.concat([_series(6), _series(7, 0, 23)]))
    pd.testing.assert_frame_equal(stream.predict(), original)


def test_failed_update_rolls_back_every_series():
    stream = incremental_regression(forecast.fit_regression(_data()))
    original = stream.predict()
    pending = pd.concat([_series(1, 24, 27), _series(2, 24, 25)])
    pending["available_at"] = pending["ds"]
    pending.loc[pending.unique_id == 2, "available_at"] = "2025-01-26"
    with pytest.raises(ValueError, match="available_at"):
        stream.update(pending)
    with pytest.raises(ValueError, match="consecutive"):
        stream.update(_series(2, 25, 26))
    with pytest.raises(ValueError, match="Unknown series"):
        stream.update(_series(4, 24, 25))
    with pytest.raises(ValueError, match="nonempty"):
        stream.update(pd.DataFrame())
    with pytest.raises(ValueError, match="distinct series"):
        stream.predict(ids=[2, 2])
    with pytest.raises(TypeError, match="FittedRegression"):
        incremental_regression(object())
    pd.testing.assert_frame_equal(stream.predict(), original)
