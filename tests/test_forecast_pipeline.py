# SPDX-License-Identifier: SUL-1.0
"""Checks panel preprocessing, released fits and forecast unit restoration."""

import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing

from falak_ml.forecast import baselines
from falak_ml.forecast import runner
from falak_ml.forecast.pipeline import PanelPipeline, PanelStep


def _data():
    """Returns a panel with nonunique indices and distinct series scales."""
    dates = pd.date_range("2021-01-01", periods=10)
    first = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": dates,
            "y": np.arange(1, 11),
            "price": np.arange(50, 60),
            "tax": np.arange(10, 20),
            "known_at": "2020-12-30",
        }
    )
    other = first.assign(unique_id="b", y=first.y * 10, price=first.price * 2)
    return pd.concat([first, other])


def test_composition_with_local_and_global_steps():
    data = _data().sample(frac=1, random_state=23)
    original = data.copy()
    scaler = preprocessing.StandardScaler(copy=False)
    pipe = PanelPipeline(
        PanelStep("boxcox", power=0),
        PanelStep(scaler, global_fit=True),
        PanelStep("minmax", columns=("price", "tax")),
    )
    fitted = pipe.fit(data)
    values = fitted.transform(data)
    expected = np.log(data.y)
    np.testing.assert_allclose(
        values.y, (expected - expected.mean()) / expected.std(ddof=0)
    )
    np.testing.assert_allclose(values.price, (data.tax - 10) / 9)
    np.testing.assert_allclose(values.tax, values.price)
    pd.testing.assert_frame_equal(
        fitted.inverse_transform(values),
        original,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    pd.testing.assert_frame_equal(data, original)
    assert not hasattr(scaler, "mean_")
    assert fitted.origin == pd.Timestamp("2021-01-11")
    assert list(fitted.training.columns) == [
        "unique_id",
        "ds",
        "y",
        "price",
        "tax",
    ]


@pytest.mark.parametrize("shared", [True, False])
def test_estimated_powers_and_reverse_prediction_order(shared):
    data = _data()
    data.loc[data.unique_id == "a", "y"] = 2
    fitted = PanelPipeline(
        PanelStep("boxcox", global_fit=shared),
        PanelStep("robust"),
    ).fit(data)
    predictions = fitted.training.rename(columns={"y": "prediction"})
    predictions["sample"] = 1
    predictions = predictions.iloc[::-1]
    restored = fitted.inverse_predictions(predictions)
    np.testing.assert_allclose(restored.prediction, data.y.iloc[::-1])
    assert (restored["sample"] == 1).all()
    assert restored.index.equals(predictions.index)


def test_local_fit_and_global_transfer():
    data = _data()
    local = PanelPipeline(PanelStep("standard")).fit(data)
    np.testing.assert_allclose(
        local.training.y.iloc[:10], local.training.y.iloc[10:]
    )
    unseen = data.assign(unique_id="new")
    with pytest.raises(ValueError, match="No local fit"):
        local.transform(unseen)
    pooled = PanelPipeline(PanelStep("standard", global_fit=True)).fit(data)
    np.testing.assert_allclose(pooled.transform(unseen).y, pooled.training.y)


def test_strict_cutoffs_and_reuse():
    data = _data()
    data["available_at"] = data.ds
    origin = pd.Timestamp("2021-01-08")
    data.loc[(data.unique_id == "a") & (data.y == 5), "available_at"] = origin
    pipe = PanelPipeline(
        PanelStep("standard"),
        PanelStep("minmax", columns=["price"]),
    )
    fitted = pipe.fit(data, origin="2021-01-08T02:00:00+02:00")
    retained = fitted.training
    assert retained.ds.max() == pd.Timestamp("2021-01-04")
    assert len(retained) == 8
    assert "forecast_releases" in retained.attrs
    assert "forecast_known_at" in retained.attrs
    retained["y"] = 0.0
    assert fitted.training.y.std() > 0
    pd.testing.assert_frame_equal(
        fitted.training, pipe.fit(data[data.ds < "2021-01-05"]).training
    )
    future = data[data.ds >= origin].drop(columns=["y", "available_at"])
    scaled = fitted.transform_future(future)
    assert "known_at" not in scaled
    np.testing.assert_allclose(scaled.price, (future.tax - 10) / 3)
    planned = fitted.transform_future(future.drop(columns="known_at"))
    pd.testing.assert_frame_equal(planned, scaled)
    with pytest.raises(ValueError, match="strictly before"):
        fitted.transform_future(future.assign(known_at=origin))
    with pytest.raises(ValueError, match="strictly before"):
        pipe.fit(data.assign(known_at=origin), origin=origin)
    with pytest.raises(ValueError, match="published history"):
        pipe.fit(data, origin="2021-01-01")
    with pytest.raises(ValueError, match="observed date"):
        pipe.fit(data, origin="2020-12-01")


def test_wrapped_model_has_fold_only_fits_and_preserves_bridge():
    source = _data()
    # Release two days after each date, also across the series boundary.
    releases = list(pd.date_range("2021-01-03", periods=10))
    source["available_at"] = releases * 2
    pipe = PanelPipeline(
        PanelStep("standard"),
        PanelStep("minmax", columns=("price",)),
    )
    seen = []

    def predict(history, future, *, freq):
        seen.append((history, future))
        return baselines.seasonal(1)(history, future, freq=freq)

    options = dict(horizon=2, windows=2, known=("price",), level=None)
    result = runner.backtest(source, {"repeat": pipe.wrap(predict)}, **options)
    plain = runner.backtest(
        source, {"repeat": baselines.seasonal(1)}, **options
    )
    pd.testing.assert_frame_equal(plain, result)
    assert len(seen) == 2
    for (history, future), count in zip(seen, (4, 6), strict=True):
        assert len(history) == 2 * count
        assert "forecast_releases" in history.attrs
        assert "forecast_known_at" in history.attrs
        assert "forecast_origin" in future.attrs
        assert len(future) == 8
        np.testing.assert_allclose(
            history.groupby("unique_id").y.mean(), 0, atol=1e-12
        )
        assert history.price.max() == pytest.approx(1)
        assert future.price.min() == pytest.approx(count / (count - 1))
    changed = source.copy()
    changed.loc[source.ds >= "2021-01-05", "y"] = 10**6
    runner.backtest(changed, {"repeat": pipe.wrap(predict)}, **options)
    pd.testing.assert_frame_equal(seen[0][0], seen[2][0])


def test_one_way_covariate_transform_does_not_block_target_inverse():
    data = _data()
    transformer = preprocessing.Normalizer()
    names = ("price", "tax")
    fitted = PanelPipeline(
        PanelStep(transformer, columns=names),
        PanelStep("standard"),
    ).fit(data)
    restored = fitted.inverse_predictions(
        fitted.training.rename(columns={"y": "prediction"})
    )
    np.testing.assert_allclose(restored.prediction, data.y)
    np.testing.assert_allclose(np.hypot(restored.price, restored.tax), 1)
    with pytest.raises(ValueError, match="inverse_transform"):
        fitted.inverse_transform(fitted.training)
    with pytest.raises(ValueError, match="inverse_transform"):
        PanelStep(transformer)


@pytest.mark.parametrize(
    "options",
    [
        {"columns": ("y", "price")},
        {"columns": "y"},
        {"columns": ("y", "y")},
        {"columns": ("ds",)},
        {"columns": ("x_at",)},
        {"columns": ()},
        {"global_fit": 1},
        {"power": np.inf},
        {"power": True},
    ],
)
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        PanelStep("boxcox", **options)


def test_rejects_bad_steps_and_columns():
    with pytest.raises(ValueError, match="Unknown"):
        PanelStep("missing")
    with pytest.raises(ValueError, match="power"):
        PanelStep("standard", power=1)
    with pytest.raises(ValueError, match="PanelStep"):
        PanelPipeline()
    pipe = PanelPipeline(PanelStep("boxcox", power=1))
    with pytest.raises(ValueError, match="callable"):
        pipe.wrap(None)
    one = _data().query("unique_id == 'a'").drop(columns="unique_id")
    fitted = pipe.fit(one)
    with pytest.raises(ValueError, match="positive"):
        fitted.transform(one.assign(y=0))
    lowest = fitted.inverse_predictions(one.assign(prediction=-2.0))
    assert lowest["prediction"].eq(0).all()
    with pytest.raises(ValueError, match="inverse domain"):
        PanelPipeline(PanelStep("boxcox", power=-1)).fit(
            one
        ).inverse_predictions(one.assign(prediction=2.0))
    with pytest.raises(ValueError, match="complete numeric"):
        fitted.transform(one.assign(y=np.nan))
    with pytest.raises(ValueError, match="Missing transform"):
        fitted.transform(one.drop(columns="y"))
    with pytest.raises(ValueError, match="exclude y"):
        fitted.transform_future(one)
    with pytest.raises(ValueError, match="prediction"):
        fitted.inverse_predictions(one)
    with pytest.raises(ValueError, match="nonempty"):
        fitted.transform(one.iloc[:0])


def test_rejects_invalid_transform_output():
    data = _data()
    with pytest.raises(ValueError, match="transform output"):
        PanelPipeline(
            PanelStep(preprocessing.PolynomialFeatures(), columns=("price",))
        ).fit(data)
    with pytest.raises(ValueError, match="Nonfinite"):
        PanelPipeline(
            PanelStep(
                preprocessing.FunctionTransformer(np.exp),
                columns=("price",),
            )
        ).fit(data.assign(price=1000))
