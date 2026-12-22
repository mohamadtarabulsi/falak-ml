# SPDX-License-Identifier: SUL-1.0
"""Checks that fixed regression weights work on selected and unseen IDs."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast


def _series(key, count=16, end="2026-01-31"):
    """Creates a retail series with known, observed and static inputs."""
    random = np.random.default_rng(key)
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range(end=end, periods=count),
            "y": random.normal(key, 2, count),
            "price": random.uniform(1, 3, count),
            "known_at": "2025-01-01",
            "stock": random.uniform(5, 20, count),
            "size": key + 2,
            "region": "west" if key % 2 else "east",
        }
    )


def _panel():
    return pd.concat([_series(1), _series(2, 10), _series(3, 7)])


def _fit(strategy):
    return forecast.fit_regression(
        _panel(),
        forecast.regression(strategy=strategy),
        horizon=4 if strategy == "recursive" else [1, 4],
        known=["price"],
        static=["size"],
        categorical=["region"],
        past=[] if strategy == "recursive" else ["stock"],
    )


def _future(fitted):
    return fitted.make_future_dataframe().assign(
        price=lambda df: df["ds"].dt.day / 10 + 1,
        known_at="2026-01-31",
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_subset_and_renamed_series_match_without_refitting(
    strategy, monkeypatch
):
    fitted = _fit(strategy)
    full = fitted.predict(future=_future(fitted))
    expected = full.loc[full.unique_id != "2"].reset_index(drop=True)

    def fail_fit(*_args, **_kwargs):
        pytest.fail("A fitted estimator was retrained")

    monkeypatch.setattr(linear_model.Ridge, "fit", fail_fit)
    selected = fitted.subset(np.array([3, 1]))
    result = selected.predict(future=_future(selected).iloc[::-1])
    pd.testing.assert_frame_equal(result, expected)
    with pytest.raises(ValueError, match="future"):
        selected.predict(future=_future(fitted))

    new = pd.concat([_series(3, 7), _series(1)])
    branch = selected.transfer(new.assign(unique_id=new.unique_id + 10))
    assert branch.categories == {"region": ("east", "west")}
    assert branch.training_rows == fitted.training_rows
    assert branch.origin == fitted.origin
    actual = branch.predict(future=_future(branch))
    pd.testing.assert_frame_equal(
        actual, expected.assign(unique_id="1" + expected.unique_id)
    )
    keys = branch.make_future_dataframe()
    pd.testing.assert_frame_equal(
        branch.get_missing_future(keys.iloc[1:]), keys.iloc[:1]
    )


def test_transfer_with_known_and_static_matches_explicit_ridge_features():
    data = _panel()
    model = forecast.regression(
        linear_model.Ridge(),
        strategy="direct",
        lags=[1],
        windows=(),
        ewm=(),
        scale=False,
        calendar=False,
    )
    fitted = forecast.fit_regression(
        data,
        model,
        horizon=[3],
        known=["price"],
        past=["stock"],
        static=["size"],
        categorical=["region"],
    )

    def features(row, price):
        return [
            row.y,
            row.stock,
            row.size,
            row.region == "east",
            row.region == "west",
            price,
        ]

    rows, labels = [], []
    for _, frame in data.groupby("unique_id"):
        for observed, target in zip(
            frame.itertuples(), frame.iloc[3:].itertuples(), strict=False
        ):
            rows.append(features(observed, target.price))
            labels.append(target.y)
    # One observed row supplies the only lag. It cannot train a lead-3 model.
    new = _series(8, 1, end="2026-02-15")
    branch = fitted.transfer(new)
    future = branch.make_future_dataframe().assign(
        price=4.0, known_at="2026-02-15"
    )
    result = branch.predict(future=future)
    regressor = linear_model.Ridge().fit(rows, labels)
    expected = regressor.predict([features(next(new.itertuples()), 4.0)])
    np.testing.assert_allclose(result.prediction, expected)
    assert result.reference.item() == new.y.item()
    assert result.ds.item() == pd.Timestamp("2026-02-18")
    with pytest.raises(ValueError, match="known_at"):
        branch.predict(future=future.assign(known_at=branch.origin))


def test_scaling_and_independent_updates():
    fitted = forecast.fit_regression(_panel(), horizon=6)
    baseline = fitted.predict()
    new = _series(2, 10)
    scaled = new.assign(unique_id=7, y=3 * new.y + 120)
    branch = fitted.transfer(scaled)
    selected = fitted.subset(pd.Index([2]))
    np.testing.assert_allclose(
        branch.predict().prediction, 3 * selected.predict().prediction + 120
    )
    selected.update(_series(2, 1, end="2026-02-01"))
    assert branch.origin == fitted.origin < selected.origin
    branch.update(_series(7, 2, end="2026-02-02"))
    assert branch.origin > selected.origin
    pd.testing.assert_frame_equal(fitted.predict(), baseline)
    pd.testing.assert_frame_equal(
        branch.subset(["7"]).predict(), branch.predict()
    )


@pytest.mark.parametrize(
    "ids",
    [[], [1, 1], [True], ["3", 1], [1.0], [None], ["4"], np.ones((1, 2))],
)
def test_invalid_selection(ids):
    fitted = forecast.fit_regression(_panel())
    with pytest.raises(ValueError):
        fitted.subset(ids)


def test_scalar_selection():
    fitted = forecast.fit_regression(_panel())
    with pytest.raises(TypeError, match="sequence"):
        fitted.subset("12")


def test_transfer_checks_features_releases_and_original_ids():
    fitted = _fit("direct").subset([1])
    new = _series(9)
    for invalid in (
        _series(2),
        _series(9, 6),
        _series(9, end="2026-01-30"),
        new.drop(index=3),
        new.drop(columns="price"),
        new.drop(columns="stock"),
        new.drop(columns="size"),
        new.assign(region="south"),
        new.assign(size=np.arange(len(new))),
        new.assign(known_at=fitted.origin),
        new.assign(available_at=fitted.origin),
        new.assign(y=np.nan),
    ):
        with pytest.raises(ValueError):
            fitted.transfer(invalid)
    branch = fitted.transfer(new.assign(available_at=new.ds))
    assert branch.origin == fitted.origin
    with pytest.raises(ValueError, match="new series IDs"):
        branch.transfer(_series(1))
    with pytest.raises(ValueError, match="Static"):
        branch.update(_series(9, 1, end="2026-02-01").assign(region="east"))
    assert branch.origin == fitted.origin


def test_expanding_statistics_survive_subsetting_and_updates():
    fitted = forecast.fit_regression(
        _panel(),
        forecast.lag_regression(expanding=True, ewm=0.3),
        horizon=4,
    )
    selected = fitted.subset([2])
    transferred = fitted.transfer(_series(2, 10).assign(unique_id=10))
    before = fitted.predict()
    expected = before.loc[before.unique_id == "2", "prediction"]
    np.testing.assert_allclose(selected.predict().prediction, expected)
    np.testing.assert_allclose(transferred.predict().prediction, expected)
    updates = _series(2, 2, end="2026-02-02")
    selected.update(updates)
    transferred.update(updates.assign(unique_id=10))
    np.testing.assert_allclose(
        selected.predict().prediction, transferred.predict().prediction
    )
    pd.testing.assert_frame_equal(fitted.predict(), before)
