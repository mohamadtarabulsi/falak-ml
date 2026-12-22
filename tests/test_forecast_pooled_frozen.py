# SPDX-License-Identifier: SUL-1.0
"""Verifies worker contracts independently of Ray and Spark scheduling."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _ridge_frozen as frozen
from falak_ml.forecast import _ridge_windows as windows


@pytest.fixture(name="rows")
def _rows():
    """Creates enough examples to fit sparse direct leads."""
    return pd.DataFrame(
        {
            "unique_id": "train",
            "ds": pd.date_range("2026-05-01", periods=24),
            "y": np.sin(np.arange(24)),
        }
    )


def _predict(rows, state, *, horizon=1, folds=0, as_of=None, independent=False):
    options = {} if as_of is None else {"as_of": as_of}
    spec = frozen.recipe(state, horizon, options)
    request = windows.Request(
        spec, folds, None, None, as_of is not None or independent, reuse=True
    )
    plan = windows.checked(windows.scan(rows, request, check_ids=True))
    models = frozen.models(state, request, plan)
    return windows.predict(rows, request, plan, models)


def test_bridge(rows):
    """Checks fixed direct predictions after the training origin."""
    model = forecast.regression(linear_model.Ridge(), strategy="direct")
    fitted = forecast.fit_regression(rows.iloc[:16], model, horizon=4)
    source = rows.assign(unique_id="new")
    result = _predict(source, fitted, as_of="2026-05-27", horizon=2)
    expected = fitted.transfer(source).predict()
    np.testing.assert_allclose(result.prediction, expected.prediction.tail(2))
    assert list(result.bridge) == [2, 2]
    with pytest.raises(ValueError, match="exceeds fitted"):
        _predict(source, fitted, as_of="2026-05-28", horizon=2)


def test_fitted_contract(rows):
    """Rejects sparse grids, overrides and hindsight fits before inference."""
    model = forecast.regression(linear_model.Ridge(), strategy="direct")
    fitted = forecast.fit_regression(rows, model, horizon=(1, 3))
    with pytest.raises(ValueError, match="fitted origin"):
        _predict(rows, fitted, folds=2)
    with pytest.raises(ValueError, match="every bridge"):
        _predict(rows, fitted, horizon=3)
    with pytest.raises(ValueError, match="override"):
        frozen.recipe(fitted, 1, {"scale": False})
    with pytest.raises(TypeError, match="fitted Ridge"):
        frozen.recipe(model, 1, {})


def test_known_release(rows):
    """Requires future features to be available strictly before prediction."""
    source = rows.assign(promo=1, known_at=rows.ds - pd.Timedelta(days=4))
    model = forecast.regression(linear_model.Ridge())
    fitted = forecast.fit_regression(source.iloc[:-1], model, known=("promo",))
    source.loc[23, "y"] = np.nan
    assert len(_predict(source, fitted)) == 1
    source.loc[23, "known_at"] = source.ds.iloc[-1]
    with pytest.raises(ValueError, match="known|[Cc]ovariate"):
        _predict(source, fitted)


def test_independent_cutoffs(rows):
    """Matches independent rolling folds and checks both schedule extremes."""
    model = forecast.regression(linear_model.Ridge(), strategy="direct")
    fitted = forecast.fit_regression(rows.iloc[:16], model, horizon=4)
    early = rows.iloc[:21].assign(unique_id="early")
    combined = pd.concat([rows, early], ignore_index=True)
    before = _predict(combined, fitted, horizon=2, folds=2, independent=True)
    separate = pd.concat(
        [_predict(part, fitted, horizon=2, folds=2) for part in (rows, early)]
    ).sort_values(["origin", "unique_id", "ds"], ignore_index=True)
    pd.testing.assert_frame_equal(before, separate)
    with pytest.raises(ValueError, match="fitted origin"):
        _predict(
            combined.iloc[:-2], fitted, horizon=2, folds=2, independent=True
        )

    combined["available_at"] = combined.ds
    combined.loc[combined.index[-3:], "available_at"] = rows.ds.iloc[-1]
    with pytest.raises(ValueError, match="exceeds fitted"):
        _predict(combined, fitted, horizon=2, independent=True)
