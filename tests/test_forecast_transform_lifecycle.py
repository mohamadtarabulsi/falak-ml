# SPDX-License-Identifier: SUL-1.0
"""Tests the state of frozen target transforms across forecast origins."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler

from falak_ml import forecast


def _history(offset=0):
    parts = []
    for key, count in ((2, 42), (1, 35)):
        time = np.arange(count)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": key + offset,
                    "ds": pd.date_range(end="2025-03-10", periods=count),
                    "y": 20 * key + 0.1 * time + np.sin(time),
                    "price": 5.0 + np.cos(time),
                    "known_at": "2024-12-01",
                    "size": key * 3,
                    "region": "east" if key == 1 else "west",
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _model(strategy="recursive", **options):
    return forecast.transform(
        forecast.regression(
            lags=(1, 3),
            windows=(4,),
            ewm=(0.1,),
            strategy=strategy,
        ),
        **options,
    )


def _zero(**options):
    return forecast.transform(
        forecast.regression(
            DummyRegressor(strategy="constant", constant=0.0),
            lags=(1,),
            windows=(),
            ewm=(),
            scale=False,
            calendar=False,
        ),
        **options,
    )


@pytest.mark.parametrize(
    "transform",
    [
        {"log1p": True},
        {"global_transformer": StandardScaler()},
        {"boxcox": True},
    ],
)
def test_recursive_hook_matches_observed_replay(transform):
    recipe = _model(differences=(1, 3), scale="robust", **transform)
    data = _history()
    compact = forecast.fit_regression(
        data, recipe, horizon=6, fitted=4, keep_last_n=3
    )
    replay = forecast.fit_regression(data, recipe, horizon=6, fitted=4)
    assert compact.retained_history == 3
    expected = replay.fitted_values().query("ds >= '2025-03-08'")
    pd.testing.assert_frame_equal(
        compact.fitted_values(), expected.reset_index(drop=True)
    )
    baseline = compact.predict()
    pd.testing.assert_frame_equal(
        compact.predict(after_predict=lambda values: values), baseline
    )

    def adjust(values):
        assert values.name == "prediction"
        assert values.index.names == ["unique_id", "ds", "horizon"]
        values.loc[values.index.get_level_values("unique_id") == "1"] += 0.15
        return values

    expected = []
    for _ in range(6):
        step = replay.predict(1)
        step["y"] = step.prediction + (step.unique_id == "1") * 0.15
        expected.append(step.y)
        replay.update(step[["unique_id", "ds", "y"]])
    actual = compact.predict(after_predict=adjust)
    np.testing.assert_allclose(
        actual.prediction, np.column_stack(expected).ravel(), rtol=1e-11
    )
    pd.testing.assert_frame_equal(compact.predict(), baseline)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
@pytest.mark.parametrize("sparse", [True, False])
def test_direct_hook_edits_independent_original_predictions(strategy, sparse):
    horizon = [2, 4] if sparse else 4
    recipe = _model(
        strategy, differences=() if sparse else (1, 3), log1p=True, scale=True
    )
    fitted = forecast.fit_regression(_history(), recipe, horizon=horizon)
    base = fitted.predict()
    leads = []

    def adjust(values):
        lead = values.index.get_level_values("horizon")
        leads.append(lead.tolist())
        return values + (lead == base.horizon.min())

    edited = fitted.predict(after_predict=adjust)
    assert len(leads) == (
        1 if strategy == "stacked" else base.horizon.nunique()
    )
    np.testing.assert_allclose(
        edited.prediction,
        base.prediction + (base.horizon == base.horizon.min()),
    )
    pd.testing.assert_frame_equal(base, fitted.predict())


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"log1p": True}, "log1p"),
        ({"boxcox": True}, "Box-Cox"),
    ],
)
def test_invalid_hook_cannot_advance_anchors(options, match):
    fitted = forecast.fit_regression(
        _history(), _zero(differences=[1], **options), horizon=3
    )
    original = fitted.predict()
    with pytest.raises(ValueError, match=match):
        fitted.predict(after_predict=lambda y: y * 0 - 2)
    with pytest.raises(ValueError, match="preserve index"):
        fitted.predict(after_predict=lambda y: y.iloc[::-1])
    with pytest.raises(ValueError, match="after_predict"):
        fitted.predict(after_predict=lambda y: y * np.nan)
    with pytest.raises(TypeError, match="callable"):
        fitted.predict(after_predict=10)
    pd.testing.assert_frame_equal(fitted.predict(), original)


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_transfer_retains_calendar_categories_and_compact_buffers(strategy):
    model = _model(strategy, differences=(1, 3), scale=True, log1p=True)
    fitted = forecast.fit_regression(
        _history(),
        model,
        horizon=4,
        known=["price"],
        categorical=["region"],
        static=["size"],
        keep_last_n=3,
        fitted=True,
    )
    target = _history(10)
    branch = fitted.subset([1]).transfer(target.sample(frac=1, random_state=5))
    assert branch.categories == fitted.categories
    assert branch.retained_history == 3
    assert branch.feature_names == fitted.feature_names

    def predict(member):
        future = member.make_future_dataframe().assign(
            price=5.0, known_at="2024-12-01"
        )
        return member.predict(future=future)

    original = predict(fitted)
    current = predict(branch)
    assert current.unique_id.unique().tolist() == ["11", "12"]
    np.testing.assert_allclose(current.prediction, original.prediction)
    np.testing.assert_allclose(current.reference, original.reference)
    updates = target.groupby("unique_id").tail(1).assign(ds=branch.origin)
    branch.update(updates.assign(y=updates.y + 1))
    advanced = predict(branch)
    np.testing.assert_allclose(advanced.reference, current.reference + 1)
    pd.testing.assert_frame_equal(predict(fitted), original)


def test_shared_target_transform_stays_frozen_on_transfer_and_update():
    data = _history()
    recipe = _zero(global_transformer=StandardScaler())
    source = forecast.fit_regression(data, recipe, horizon=3)
    target = _history(10).assign(y=lambda f: f.y * 5)
    branch = source.transfer(target)
    np.testing.assert_allclose(branch.predict().prediction, data.y.mean())
    update = target.groupby("unique_id").tail(1).assign(ds=branch.origin)
    branch.update(update.assign(y=1000.0))
    np.testing.assert_allclose(branch.predict().prediction, data.y.mean())
    np.testing.assert_allclose(branch.predict().reference, 1000.0)


def test_local_transform_calibrates_on_transfer_and_stays_fixed_on_update():
    source = forecast.fit_regression(_history(), _zero(scale=True), horizon=2)
    target = _history(10).assign(y=lambda f: f.y * 5)
    branch = source.transfer(target)
    expected = np.repeat(target.groupby("unique_id").y.mean().to_numpy(), 2)
    np.testing.assert_allclose(branch.predict().prediction, expected)
    update = target.groupby("unique_id").tail(1).assign(ds=branch.origin)
    branch.update(update.assign(y=1000.0))
    np.testing.assert_allclose(branch.predict().prediction, expected)
    np.testing.assert_allclose(branch.predict().reference, 1000.0)


def test_transfer_rejects_unreleased_inputs_before_differencing():
    source = forecast.fit_regression(
        _history(),
        _model(differences=[1, 3]),
        horizon=2,
        categorical=["region"],
        known=["price"],
    ).subset([1])
    target = _history(10)
    delayed = target.assign(available_at=target.ds)
    delayed.loc[0, "available_at"] = source.origin
    with pytest.raises(ValueError, match="available_at"):
        source.transfer(delayed)
    with pytest.raises(ValueError, match="known_at"):
        source.transfer(target.assign(known_at=source.origin))
    with pytest.raises(ValueError, match="unknown category"):
        source.transfer(target.assign(region="south"))
    with pytest.raises(ValueError, match="new series"):
        source.transfer(_history().query("unique_id == 2"))
    with pytest.raises(ValueError, match="precede"):
        source.transfer(target.assign(ds=target.ds - pd.Timedelta(1, "D")))
