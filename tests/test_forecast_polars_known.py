# SPDX-License-Identifier: SUL-1.0
"""Verifies Polars per-lead availability checks and missing-key reports."""

import numpy as np
import pytest

from falak_ml import forecast

pl = pytest.importorskip("polars")
_FEATURES = {"known": ("p", "q"), "known_by_horizon": {1: ["p"], 2: []}}


def _history():
    return pl.DataFrame(
        dict(
            ds=range(30),
            y=[i % 3 * 5 + i for i in range(30)],
            p=[i % 3 for i in range(30)],
            q=range(30),
            known_at=range(-1, 29),
        )
    )


def _future():
    return pl.DataFrame(
        {
            "ds": [30, 31],
            "p": [2, None],
            "q": [None, None],
            "known_at": [29, None],
        }
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_known_mask_applies_before_callbacks_and_fitting(strategy, tmp_path):
    """An unused feature never reaches the model, even if it is supplied."""
    opts = dict(horizon=2, freq=1, strategy=strategy, **_FEATURES)
    fitted = forecast.fit_polars(_history(), **opts)
    observed = []

    def capture(frame):
        observed.extend(frame.select("horizon", "p", "q").rows())
        return frame

    expected = fitted.predict(_future(), before_predict=capture)
    assert observed == [(1, 2, 0), (2, 0, 0)]
    changed = forecast.fit_polars(
        _history().with_columns(q=pl.col("y") * 1e6), **opts
    )
    actual = changed.predict(_future().with_columns(q=1e10))
    assert actual.equals(expected)
    path = tmp_path / "model.falak"
    fitted.save(path)
    assert forecast.load_polars(path).predict(_future()).equals(expected)


@pytest.mark.parametrize(
    "column,values,error",
    [
        ("known_at", [30, None], "strictly before"),
        ("known_at", [None, None], "Missing known"),
        ("p", [None, None], "Missing known"),
    ],
)
def test_active_feature_needs_value_and_strict_release(column, values, error):
    model = forecast.fit_polars(_history(), horizon=2, freq=1, **_FEATURES)
    future = _future().with_columns(pl.Series(column, values))
    assert model.get_missing_future(future).is_empty()
    with pytest.raises(ValueError, match=error):
        model.predict(future)


def test_missing_keys_sparse_lazy_and_disk(tmp_path):
    data = pl.concat(
        [
            _history().with_columns(unique_id=pl.lit(value))
            for value in ("a", "b")
        ]
    )
    model = forecast.fit_polars(
        data, horizon=[1, 3], freq=1, known=("p",), known_by_horizon={3: []}
    )
    grid = model.make_future_dataframe()
    assert grid["ds"].to_list() == [30, 32, 30, 32]
    assert model.get_missing_future(grid.head(0)).equals(grid)
    expected = grid.slice(1)
    plan = grid.head(1)
    assert model.get_missing_future(plan.lazy()).equals(expected)
    path = tmp_path / "plan.parquet"
    plan.write_parquet(path)
    assert model.get_missing_future(path).equals(expected)
    with pytest.raises(ValueError, match="Duplicate"):
        model.get_missing_future(pl.concat([plan, plan]))


@pytest.mark.parametrize(
    "params",
    [dict(strategy="recursive"), dict(differences=(1,))],
)
def test_missing_keys_includes_required_intermediate_dates(params):
    model = forecast.fit_polars(
        _history().with_columns(known_at=pl.col("ds") - 3),
        horizon=[1, 3],
        freq=1,
        known=["p"],
        **params,
    )
    assert model.get_missing_future(pl.DataFrame({"ds": [30, 32]}))[
        "ds"
    ].to_list() == [31]


@pytest.mark.parametrize(
    "selection,strategy",
    [
        ({2: []}, "direct"),
        ({1: ["p", "p"]}, "direct"),
        ({3: ["r"]}, "direct"),
        ({1: []}, "recursive"),
    ],
)
def test_invalid_known_selection(selection, strategy):
    with pytest.raises(ValueError):
        forecast.fit_polars(
            _history(),
            horizon=[1, 3],
            freq=1,
            strategy=strategy,
            known=["p"],
            known_by_horizon=selection,
        )


def test_cv_gap_uses_absolute_lead():
    args = dict(windows=2, horizon=1, gap=1, freq=1)
    actual = forecast.polars_cv(
        _history(), known=["p"], known_by_horizon={2: []}, **args
    )
    expected = forecast.polars_cv(_history(), **args)
    np.testing.assert_allclose(actual["prediction"], expected["prediction"])
    assert actual["horizon"].to_list() == [2, 2]


def test_run_persists_masked_future(tmp_path):
    def run(future):
        data = pl.concat([_history(), future], how="diagonal_relaxed")
        return forecast.polars_run(
            data, horizon=2, windows=2, freq=1, **_FEATURES
        )

    result = run(_future())
    path = tmp_path / "model.falak"
    result.fitted.save(path)
    predicted = forecast.load_polars(path).predict()
    assert predicted.equals(result.fitted.predict(_future()))
    assert result.backtest.height == 4
    with pytest.raises(ValueError, match="Missing known"):
        run(_future().with_columns(p=None))
