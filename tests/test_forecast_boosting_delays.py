# SPDX-License-Identifier: SUL-1.0
"""Tests out-of-time boosting when observation delays differ across IDs."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.boosting import fit_boosted_regression
from falak_ml.forecast.regression import regression

_DATES = pd.date_range("2024-01-01", periods=90)
_ISSUE = _DATES[80]


def _part(key, start, delay):
    """Creates a series with one-day-ahead promotions."""
    dates = _DATES[start:]
    steps = np.arange(start, len(_DATES))
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": dates,
            "y": steps + start * 2,
            "available_at": dates + pd.Timedelta(days=delay),
            "promo": steps % 3,
            "known_at": dates - pd.Timedelta(days=1),
            "sensor": steps % 7,
            "region": ["east", "west"][start % 2],
            "weight": steps % 3,
        }
    )


def _panel():
    specs = [("z", 0, 0), ("a", 3, 2), ("m", 5, 0), ("k", 6, 2)]
    return pd.concat([_part(*spec) for spec in specs]).sample(
        frac=1, random_state=42
    )


def _fit(data, engine, strategy):
    model = regression(lags=[1, 3], windows=(), scale=False, strategy=strategy)
    return fit_boosted_regression(
        data,
        engine,
        validation_size=14,
        model=model,
        issue_at=_ISSUE,
        horizon=2,
        known=["promo"],
        past=["sensor"],
        categorical=["region"],
        sample_weight="weight",
        known_by_horizon={2: ()},
        rounds=8,
        patience=2,
    )


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost", "catboost"])
@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_issue_cohorts_ignore_unreleased_values(engine, strategy):
    """A shared issue must exclude even targets released exactly at issue."""
    pytest.importorskip(engine)
    data = _panel()
    fields = ["unique_id", "ds", "known_at", "promo"]
    future = data.loc[data.ds.between(_ISSUE, _DATES[81]), fields]
    fit = _fit(data, engine, strategy)
    result = fit.predict(future=future)
    assert set(result.origin) == {_ISSUE}
    assert result.unique_id.tolist() == list("aakkmmzz")
    assert result.bridge.tolist() == [2, 2, 2, 2, 0, 0, 0, 0]
    assert result.reference.tolist() == [83, 83, 89, 89, 89, 89, 79, 79]
    assert result.horizon.tolist() == [1, 2] * 4
    assert result.ds.tolist() == [_ISSUE, _DATES[81]] * 4
    assert set(fit.validation.cutoff) == {_DATES[66]}
    assert fit.validation.horizon.tolist() == [1, 2, 1, 2]
    rows = fit.validation_predictions
    assert rows.origin.min() == _DATES[66]
    assert ((rows.ds - rows.origin).dt.days == rows.horizon - 1).all()
    assert (rows.sample_weight > 0).all()
    assert set(rows.loc[rows.bridge == 0, "unique_id"]) == {"z", "m"}
    assert set(rows.loc[rows.bridge == 2, "unique_id"]) == set("zamk")
    data.loc[
        data.available_at >= _ISSUE, ["y", "sensor", "promo", "weight"]
    ] = 12345
    changed = _fit(data, engine, strategy)
    pd.testing.assert_frame_equal(changed.validation, fit.validation)
    pd.testing.assert_frame_equal(changed.validation_predictions, rows)
    pd.testing.assert_frame_equal(changed.predict(future=future), result)


def test_future_requires_the_exact_issue_grid():
    """No bridge features are needed for direct lead selection."""
    pytest.importorskip("lightgbm")
    data = _panel()
    fit = _fit(data, "lightgbm", "direct")
    fields = ["unique_id", "ds", "known_at", "promo"]
    future = data.loc[data.ds == _ISSUE, fields]
    first = fit.predict(1, future=future)
    assert len(first) == 4
    with pytest.raises(ValueError, match="future IDs"):
        fit.predict(1, future=future.iloc[1:])
    with pytest.raises(ValueError, match="strictly before"):
        fit.predict(1, future=future.assign(known_at=_ISSUE))
    with pytest.raises(ValueError, match="horizon"):
        fit.predict(0)


@pytest.mark.parametrize("freq", ["D", "MS"])
def test_training_purge_and_sparse_leads(freq):
    """Training targets at both boundaries must be released before cutoff."""
    pytest.importorskip("lightgbm")
    dates = pd.date_range("2015-01-01", periods=82, freq=freq)
    data = pd.DataFrame(
        {"ds": dates[:-2], "available_at": dates[2:], "y": range(80)}
    )
    fitted = fit_boosted_regression(
        data,
        validation_size=12,
        horizon=[1, 3],
        model=regression(lags=(1,), windows=(), scale=False, strategy="direct"),
        issue_at=dates[80],
        freq=freq,
        rounds=5,
        patience=2,
    )
    # The 78 visible observations end at index 77, so cutoff is 66.
    # Targets 3..63 and 5..63 have been released strictly before cutoff.
    assert fitted.validation.cutoff.tolist() == [dates[66]] * 2
    assert fitted.validation.training_rows.tolist() == [61, 59]
    assert fitted.validation.validation_rows.tolist() == [12, 10]
    output = fitted.predict()
    assert output.ds.tolist() == [
        dates[80],
        pd.date_range(dates[80], periods=3, freq=freq)[-1],
    ]
    assert output.horizon.tolist() == [1, 3]
    assert output.bridge.tolist() == [2, 2]
    assert output.reference.tolist() == [77, 77]


def test_late_release_blocks_the_rest_of_the_series():
    """A released tail after a gap must not advance the lag state."""
    pytest.importorskip("lightgbm")
    frame = _part("a", 0, 0)
    frame.loc[75, "available_at"] = _ISSUE
    fit = fit_boosted_regression(
        frame, validation_size=12, issue_at=_ISSUE, rounds=5
    )
    assert fit.predict().reference.tolist() == [74]
    assert fit.predict().bridge.tolist() == [5]
    assert fit.validation_predictions.ds.max() == _DATES[74]


def test_rejects_invalid_issues_delays_and_splits():
    """Unusable panels fail before invoking any optional engine."""
    data = _panel()
    with pytest.raises(ValueError, match="direct or stacked"):
        fit_boosted_regression(
            data,
            validation_size=12,
            issue_at=_ISSUE,
            model=regression(scale=False),
        )
    with pytest.raises(ValueError, match="ISO timestamps"):
        fit_boosted_regression(data, validation_size=12, issue_at="now")
    with pytest.raises(ValueError, match="off the issue_at grid"):
        fit_boosted_regression(
            data, validation_size=12, issue_at=_ISSUE + pd.Timedelta(hours=1)
        )
    with pytest.raises(ValueError, match="Every ID"):
        fit_boosted_regression(
            data.assign(
                available_at=data.available_at.mask(
                    data.unique_id == "k", _DATES[-1]
                )
            ),
            validation_size=12,
            issue_at=_ISSUE,
        )
    with pytest.raises(ValueError, match="earlier training"):
        fit_boosted_regression(data, validation_size=80, issue_at=_ISSUE)
    with pytest.raises(ValueError, match="longest lead"):
        fit_boosted_regression(
            data, validation_size=2, horizon=3, issue_at=_ISSUE
        )
