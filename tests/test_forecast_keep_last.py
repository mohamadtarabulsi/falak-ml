# SPDX-License-Identifier: SUL-1.0
"""Compact regression state must be equivalent before and after updates."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import persistence_schema


def _series(key, count=50, end="2025-01-31"):
    rng = np.random.default_rng(key)
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range(end=end, periods=count),
            "y": rng.normal(10 * key, 2, count),
            "price": rng.uniform(1, 4, count),
            "stock": rng.uniform(5, 8, count),
            "wt": rng.uniform(0.1, 1, count),
            "known_at": "2024-01-01",
            "size": key + 3,
            "region": "east" if key % 2 else "west",
        }
    )


def _assert_equivalent(full, compact):
    future = full.make_future_dataframe().assign(
        price=lambda frame: frame.ds.dt.day / 10 + 1, known_at="2024-01-01"
    )
    assert full.retained_history == 4
    assert compact.retained_history == 3
    assert full.feature_names == compact.feature_names
    assert full.training_rows == compact.training_rows
    assert full.categories == compact.categories
    pd.testing.assert_frame_equal(
        future.drop(columns=["price", "known_at"]),
        compact.make_future_dataframe(),
    )
    pd.testing.assert_frame_equal(
        full.predict(future=future),
        compact.predict(future=future),
        check_exact=True,
    )


def _assert_diagnostics(full, compact):
    values = full.fitted_values()
    expected = values[values.ds >= pd.Timestamp("2025-01-29")]
    assert len(expected) > 3 * values.unique_id.nunique()
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        compact.fitted_values(),
        check_exact=True,
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_retained_state_round_trip(tmp_path, strategy):
    """Selected leads and covariates survive updates, transfer and reload."""
    data = pd.concat([_series(1), _series(2, 41)], ignore_index=True)
    model = forecast.regression(
        strategy=strategy, lags=(1, 3), windows=(2, 4), ewm=(0.8, 0.2)
    )
    recursive = strategy == "recursive"
    options = dict(
        known=["price"],
        static=["size"],
        categorical=["region"],
        past=[] if recursive else ["stock"],
        sample_weight="wt",
        horizon=4 if recursive else [1, 3, 7],
        fitted=4 if recursive else True,
    )
    full = forecast.fit_regression(data, model, **options)
    compact = forecast.fit_regression(data, model, keep_last_n=3, **options)
    _assert_diagnostics(full, compact)
    _assert_equivalent(full, compact)
    _assert_equivalent(full.subset([1]), compact.subset([1]))
    _assert_equivalent(full.transfer(_series(3)), compact.transfer(_series(3)))
    path = tmp_path / "regression.npz"
    forecast.save_regression(compact, path)
    restored = forecast.load_regression(path)
    _assert_equivalent(full, restored)
    with pytest.raises(ValueError, match="fitted=True"):
        restored.fitted_values()
    for count, end in [(1, "2025-02-01"), (9, "2025-02-10")]:
        observations = pd.concat(
            [_series(key, count, end) for key in (1, 2)], ignore_index=True
        )
        full.update(observations)
        _assert_equivalent(full, compact.update(observations))
        _assert_equivalent(full, restored.update(observations))


@pytest.mark.parametrize("difference", [False, True])
def test_prepared_lag_statistic_replay(difference):
    """Truncation happens after differenced paths return to target levels."""
    model = forecast.lag_regression(
        lags=(1,),
        rolling=(3,),
        expanding=True,
        statistics=("mean", "std"),
        ewm=0.3,
        offset=2,
        scale=True,
    )
    if difference:
        model = forecast.transform(model, differences=[1, 2])
    prepared = forecast.preprocess_regression(_series(1), model, horizon=10)
    compact = prepared.fit(fitted=5, keep_last_n=3)
    full = prepared.fit(fitted=5)
    _assert_diagnostics(full, compact)
    for count, end in [(1, "2025-02-01"), (7, "2025-02-08")]:
        pd.testing.assert_frame_equal(
            full.predict(), compact.predict(), check_exact=True
        )
        observed = _series(1, count, end)
        full.update(observed)
        compact.update(observed)
    pd.testing.assert_frame_equal(
        full.predict(), compact.predict(), check_exact=True
    )


def test_reject_unreleased_data_without_mutating_state():
    """Only earlier releases are valid even with a much shorter history."""
    model = forecast.fit_regression(_series(1), known=["price"], keep_last_n=6)
    future = model.make_future_dataframe().assign(
        price=2, known_at="2024-01-01"
    )
    expected = model.predict(future=future)
    with pytest.raises(ValueError):
        model.predict(future=future.assign(known_at=model.origin))
    observation = _series(1, 1, "2025-02-01")
    with pytest.raises(ValueError):
        model.update(observation.assign(available_at="2025-02-02"))
    with pytest.raises(ValueError):
        model.transfer(_series(2).assign(available_at=model.origin))
    pd.testing.assert_frame_equal(
        expected, model.predict(future=future), check_exact=True
    )


@pytest.mark.parametrize("keep", [0, -2, True, 4.0, "5", 5])
def test_reject_unsafe_history_limit(keep):
    """The default features need six prior observations after an append."""
    with pytest.raises((TypeError, ValueError), match="keep_last_n"):
        forecast.fit_regression(_series(1), keep_last_n=keep)


@pytest.mark.parametrize("keep", [1, 100])
def test_does_not_expand_short_lags(keep):
    """A budget is an upper bound, including with a one-step model."""
    model = forecast.regression(lags=(1,), windows=(), ewm=())
    full = forecast.fit_regression(_series(1), model, fitted=True)
    compact = forecast.fit_regression(
        _series(1), model, fitted=True, keep_last_n=keep
    )
    assert compact.retained_history == 1
    assert "compact" not in persistence_schema.describe(compact)
    pd.testing.assert_frame_equal(full.predict(20), compact.predict(20))
    pd.testing.assert_frame_equal(
        full.fitted_values().tail(keep).reset_index(drop=True),
        compact.fitted_values(),
    )


@pytest.mark.parametrize("flag", [False, 1, True])
def test_reject_invalid_compact_manifest(flag):
    model = forecast.regression(lags=(1,), windows=(), ewm=())
    fitted = forecast.fit_regression(_series(1), model)
    info = json.loads(json.dumps(persistence_schema.describe(fitted)))
    info["compact"] = flag
    with pytest.raises(ValueError, match="compact"):
        persistence_schema.parse(info)
