# SPDX-License-Identifier: SUL-1.0
"""Replays observed updates and fitted paths under frozen transformations."""

import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing
from sklearn.dummy import DummyRegressor

from falak_ml import forecast


def _data(lengths=(36, 36)):
    parts = []
    for key, count in zip(("a", "b"), lengths):
        time = np.arange(count)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range(end="2025-02-01", periods=count),
                    "y": 10 + time + np.sin(time),
                    "region": key.upper(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _constant(strategy="recursive"):
    return forecast.regression(
        DummyRegressor(strategy="constant", constant=0.0),
        lags=(1,),
        windows=(),
        ewm=(),
        scale=False,
        calendar=False,
        strategy=strategy,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"differences": (1, 7), "scale": "robust"},
        {"differences": "kpss", "log1p": True},
        {"boxcox": True},
        {"global_transformer": preprocessing.StandardScaler(), "scale": True},
    ],
)
def test_equivalent_to_panel_strategy(options):
    data = _data()
    model = forecast.transform(forecast.regression(), **options)
    fitted = forecast.fit_regression(data, model, horizon=4, fitted=True)
    actual = fitted.predict()
    expected = forecast.predict(data, {"test": model}, horizon=4)
    np.testing.assert_allclose(actual.prediction, expected.prediction)
    np.testing.assert_allclose(actual.reference, data.y.iloc[-1])
    diagnostics = fitted.fitted_values()
    assert np.isfinite(diagnostics.prediction).all()
    targets = data.set_index(["unique_id", "ds"]).y
    keys = pd.MultiIndex.from_frame(diagnostics[["unique_id", "ds"]])
    np.testing.assert_array_equal(diagnostics.actual, targets.reindex(keys))


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_fitted_paths_replay_without_future_observations(strategy):
    data = _data((28, 22))
    recipe = forecast.transform(
        _constant(strategy), differences=[1, 3], log1p=True
    )
    prepared = forecast.preprocess_regression(
        data, recipe, horizon=5, categorical=["region"]
    )
    assert prepared.feature_names == (
        "lag1",
        "category_region=A",
        "category_region=B",
        *(("lead",) if strategy == "stacked" else ()),
    )
    fitted = prepared.fit(fitted=5 if strategy == "recursive" else True)
    assert fitted.categories == {"region": ("A", "B")}
    assert fitted.feature_names == prepared.feature_names
    assert sum(fitted.training_rows) == len(prepared.to_frame())
    assert prepared.to_frame().actual.min() > 10
    rows = fitted.fitted_values()
    assert rows.horizon.max() == 5
    for (key, origin), group in rows.groupby(["unique_id", "origin"]):
        source = data.loc[(data.unique_id == key) & (data.ds < origin)]
        values = list(np.log1p(source.y))
        for _ in group.index:
            values.append(values[-1] + values[-3] - values[-4])
        np.testing.assert_allclose(
            group.sort_values("horizon").prediction,
            np.expm1(values[-len(group) :]),
        )


@pytest.mark.parametrize(
    "options",
    [
        {"boxcox": True},
        {"log1p": True},
        {"global_transformer": preprocessing.StandardScaler()},
    ],
)
def test_update_in_chunks_matches_observed_second_difference(options):
    data = _data((31, 30))
    train = data.loc[data.ds < "2025-01-27"]
    updates = data.loc[data.ds >= "2025-01-27"]
    recipe = forecast.transform(_constant(), differences=[1, 3], **options)
    fitted = forecast.fit_regression(train, recipe, horizon=6)
    part = fitted.subset(["b"])
    original = fitted.predict()
    future = part.make_future_dataframe()
    assert len(part.get_missing_future(future.iloc[1:])) == 1
    part.update(
        updates.loc[(updates.unique_id == "b") & (updates.ds < "2025-01-29")]
    )
    part.update(
        updates.loc[(updates.unique_id == "b") & (updates.ds >= "2025-01-29")]
    )
    pd.testing.assert_frame_equal(fitted.predict(), original)
    assert fitted.update(updates) is fitted
    assert fitted.origin == pd.Timestamp("2025-02-02")
    full = fitted.predict()
    np.testing.assert_allclose(
        part.predict().prediction, full.prediction.iloc[6:]
    )
    np.testing.assert_allclose(part.predict().reference, data.y.iloc[-1])
    if "boxcox" not in options:
        values = data.loc[data.unique_id == "b", "y"]
        path = list(np.log1p(values) if "log1p" in options else values)
        for _ in range(6):
            path.append(path[-1] + path[-3] - path[-4])
        expected = np.expm1(path[-6:]) if "log1p" in options else path[-6:]
        np.testing.assert_allclose(part.predict().prediction, expected)


@pytest.mark.parametrize("option", ["boxcox", "log1p"])
def test_failed_update_cannot_advance_lags_or_anchors(option):
    data = _data()
    recipe = forecast.transform(_constant(), differences=1, **{option: True})
    fitted = forecast.fit_regression(data, recipe)
    expected = fitted.predict()
    update = fitted.make_future_dataframe().assign(y=[10.0, -1.0])
    with pytest.raises(ValueError, match="Box-Cox|log1p"):
        fitted.update(update)
    with pytest.raises(ValueError, match="every fitted ID"):
        fitted.update(update.iloc[:1])
    with pytest.raises(ValueError, match="consecutive"):
        fitted.update(update.assign(ds="2025-02-04", y=30.0))
    pd.testing.assert_frame_equal(fitted.predict(), expected)


def test_sparse_leads_when_not_differencing_and_frozen_scaling():
    recipe = forecast.transform(_constant("direct"), scale=True)
    fitted = forecast.fit_regression(_data(), recipe, horizon=[1, 3])
    expected = fitted.predict().prediction
    fitted.update(fitted.make_future_dataframe(1).assign(y=1000))
    np.testing.assert_allclose(fitted.predict().prediction, expected)
    assert len(fitted.make_future_dataframe()) == 4
    assert len(fitted.training_rows) == 2


def test_truncated_observations_retain_release_constraints():
    data = _data((25,))
    data["available_at"] = data["ds"]
    data.loc[0, "available_at"] = data.ds.iloc[13]
    recipe = forecast.transform(_constant(), differences=[1, 3])
    rows = forecast.fit_regression(
        data, recipe, horizon=2, fitted=True
    ).fitted_values()
    assert rows.origin.min() == data.ds.iloc[14]


def test_incomplete_direct_paths_cannot_use_observations_to_restore_leads():
    data = _data((25,))
    data["price"] = data["y"] * 2
    data["known_at"] = pd.Timestamp("2020-01-01")
    data.loc[12, "known_at"] = data.ds.iloc[12]
    recipe = forecast.transform(_constant("direct"), differences=1)
    prepared = forecast.preprocess_regression(
        data, recipe, horizon=3, known=["price"]
    )
    assert data.ds.iloc[12] in set(prepared.to_frame().origin)
    rows = prepared.fit(fitted=True).fitted_values()
    assert data.ds.iloc[12] not in set(rows.origin)
    assert rows.loc[rows.origin == data.ds.iloc[11], "horizon"].tolist() == [1]
