# SPDX-License-Identifier: SUL-1.0
"""Check sparse lead training, forecast plans and calibration."""

import numpy as np
import pytest
from sklearn import base

from falak_ml.forecast import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _data(size=32):
    return pl.DataFrame(
        {
            "ds": range(size),
            "y": np.arange(size) ** 2,
            "promo": np.arange(size) % 3,
            "known_at": np.arange(size) - 9,
        }
    )


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
def test_sparse_leads(strategy):
    """Common predictions and lead-specific intervals match dense results."""
    options = dict(
        strategy=strategy, freq=1, windows=8, refit=2, level=0.5, step=1
    )
    dense = polars_run(_data(), horizon=5, **options)
    sparse = polars_run(_data(), horizon=[2, 5], **options)
    selected = pl.col("horizon").is_in([2, 5])
    assert sparse.backtest.equals(dense.backtest.filter(selected))
    assert sparse.future.equals(dense.future.filter(selected))
    expected = [2, 5] if strategy == "direct" else [1]
    assert list(sparse.fitted.estimators["ridge"]) == expected
    assert sparse.leaderboard["n"].item() == 16


class _Lead(base.BaseEstimator):
    """Require only the selected lead numbers as training inputs."""

    def fit(self, features, values):
        """Check stacked training labels and lead features."""
        assert set(features[:, -1]) == {2, 5}
        np.testing.assert_allclose(
            values, (np.sqrt(features[:, 0]) + features[:, -1]) ** 2
        )
        return self

    def predict(self, features):
        """Return a prediction depending on lead."""
        return features[:, -1]


def test_stacked():
    """Fit and score only the selected targets with one pooled model."""
    run = polars_run(
        _data(),
        {"lead": _Lead()},
        horizon=np.array([2, 5]),
        strategy="stacked",
        freq=1,
        windows=2,
        lags=(1,),
    )
    assert run.backtest["origin"].to_list() == [22, 22, 27, 27]
    assert run.future["prediction"].to_list() == [2, 5]
    assert run.future["ds"].to_list() == [33, 36]


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_sparse_plans(strategy):
    """Require only covariates needed to predict each selected lead."""
    opts = dict(strategy=strategy, horizon=[2, 5], freq=1, known=("promo",))
    fit = fit_polars(_data(), **opts)
    full = _data(37).tail(5).with_columns(y=pl.lit(None, pl.Int64))
    compact = full.filter(pl.col("ds").is_in([33, 36]))
    required = full if strategy == "recursive" else compact
    assert fit.make_future_dataframe()["ds"].equals(required["ds"])
    expected = fit.predict(required.reverse())
    assert expected["ds"].to_list() == [33, 36]
    assert polars_run(_data().vstack(full), windows=2, **opts).future.equals(
        expected
    )
    first = "33" if strategy != "recursive" else "32 to 35"
    with pytest.raises(ValueError, match=f"No row for series on {first}"):
        fit.predict(compact.tail(1))
    late = full.with_columns(
        known_at=pl.when(pl.col("ds") == 32).then(32).otherwise("known_at")
    )
    appended = fit_polars(_data().vstack(late), **opts)
    if strategy == "recursive":
        with pytest.raises(ValueError, match="known_at"):
            appended.predict()
    else:
        assert appended.predict().equals(expected)
    fit.update(_data(33).tail(1))
    assert fit.make_future_dataframe()["ds"].equals(required["ds"] + 1)


@pytest.mark.parametrize(
    "invalid", [[], [1, 1], [2, 1], [0, 3], [False], "7", np.array([[1]])]
)
def test_invalid_leads(invalid):
    """Reject ambiguous, empty and nonpositive lead lists."""
    with pytest.raises(ValueError, match="lead|horizon"):
        fit_polars(_data(), horizon=invalid, freq=1)
