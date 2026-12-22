# SPDX-License-Identifier: SUL-1.0
"""Check estimator schedules and fixed history on Polars panels."""

import numpy as np
import pytest
from sklearn import base, dummy

from falak_ml.forecast import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _data():
    return pl.DataFrame({"ds": range(40), "y": np.arange(40) ** 2})


class _Recent(base.BaseEstimator):
    """Return the last training label plus the current lag."""

    def fit(self, features, values):
        """Retain the last target only."""
        assert len(features) == len(values)
        self.latest_ = values[-1]
        return self

    def predict(self, features):
        """Use the current lag even between fits."""
        return self.latest_ + features[:, 0]


@pytest.mark.parametrize("refit", [True, False, 1, 2, 3, 9])
def test_schedule(refit):
    """Keep fitted weights until due and fit fresh for production."""
    result = polars_run(
        _data(),
        {"recent": _Recent()},
        horizon=2,
        windows=5,
        freq=1,
        lags=(1,),
        step=3,
        refit=refit,
    )
    for row in result.backtest.to_dicts():
        origin = row["origin"]
        gap = ((origin - 26) // 3) % (refit or 5)
        last = origin - gap * 3 - 1
        assert row["prediction"] == last**2 + (origin - 1) ** 2
    assert result.future["prediction"].to_list() == [2 * 39**2] * 2


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_max_history(strategy):
    """Recompute expanding features and targets from each rolling start."""
    options = dict(
        horizon=3,
        freq=1,
        lags=(2,),
        strategy=strategy,
        expanding=True,
        statistics=("mean",),
        ewm=0.2,
    )
    data = _data()
    result = polars_run(data, **options, windows=3, step=1, max_history=12)
    for origin in [35, 36, 37, 40]:
        expected = fit_polars(data.slice(origin - 12, 12), **options)
        table = result.future if origin == 40 else result.backtest
        actual = table.filter(pl.col("origin") == origin)
        np.testing.assert_allclose(
            actual["prediction"], expected.predict()["prediction"]
        )


def test_late_training_labels():
    """Use recent released labels only, without older backfill."""
    data = _data().with_columns(available_at=pl.col("ds") + 1)
    result = polars_run(
        data,
        {"mean": dummy.DummyRegressor()},
        horizon=1,
        windows=3,
        freq=1,
        lags=(2,),
        max_history=6,
        refit=2,
    )
    assert result.backtest["prediction"].to_list() == pytest.approx(
        [
            np.mean(np.arange(33, 36) ** 2),
            np.mean(np.arange(33, 36) ** 2),
            np.mean(np.arange(35, 38) ** 2),
        ]
    )


def test_update_and_resume():
    """Bound expanding state after multi-step updates and restore it."""
    options = dict(horizon=2, freq=1, lags=(1,), expanding=True, max_history=10)
    fresh = fit_polars(_data().head(35), **options)
    updated = fit_polars(_data().head(35), **options).update(_data().tail(5))
    assert updated.checkpoint()["ds"].to_list() == list(range(30, 40))
    fresh.resume(updated.checkpoint())
    assert fresh.predict().equals(updated.predict())
    with pytest.raises(ValueError, match="full history"):
        fresh.resume(updated.checkpoint().tail(9))


@pytest.mark.parametrize(
    "key,value",
    [("refit", 0), ("refit", 2.5), ("max_history", True), ("max_history", -1)],
)
def test_invalid_schedule(key, value):
    """No silent conversion of floats, zero or negative periods."""
    with pytest.raises(ValueError, match=key):
        polars_run(_data(), horizon=1, windows=3, freq=1, **{key: value})
