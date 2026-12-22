# SPDX-License-Identifier: SUL-1.0
"""Exercise pooled target transformations across the Polars lifecycle."""

import json

import numpy as np
import pytest
from sklearn import preprocessing
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from falak_ml.forecast import polars_archive
from falak_ml.forecast.polars_cv import polars_cv
from falak_ml.forecast.polars_persistence import load_polars
from falak_ml.forecast.polars_preprocess import preprocess_polars
from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _data(start=0, end=24, name="A", shift=0):
    dates = np.arange(start, end)
    return pl.DataFrame(
        {"unique_id": [name] * len(dates), "ds": dates, "y": dates + shift}
    )


def _options():
    return dict(
        freq=1,
        lags=(1,),
        horizon=(1, 3),
        global_transformer=preprocessing.StandardScaler(),
    )


def _zero():
    return {"zero": DummyRegressor(strategy="constant", constant=0)}


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_shared_training_statistics(strategy):
    """Pool observations once and restore diagnostics and subset forecasts."""
    panel = pl.concat([_data(), _data(10, name="B", shift=200)])
    options = _options()
    mean = panel["y"].mean()
    prepared = preprocess_polars(panel.lazy(), strategy=strategy, **options)
    training = prepared.to_frame()
    targets = training.join(panel, on=["unique_id", "ds"])["y_right"]
    expected = (targets - mean) / panel["y"].std(ddof=0)
    np.testing.assert_allclose(training["y"], expected)
    assert not hasattr(options["global_transformer"], "mean_")
    fitted = prepared.fit(_zero(), fitted=True)
    for rows in (fitted.fitted_values(), fitted.subset(["B"]).predict()):
        np.testing.assert_allclose(rows["prediction"], mean)
    assert fitted.fitted_values()["actual"].min() == 1


def test_released_only():
    """Exclude labels published exactly at issue time and freeze until refit."""
    panel = _data(end=14).with_columns(
        available_at=pl.when(pl.col("ds") == 9).then(10).otherwise(pl.col("ds"))
    )
    options = dict(
        models=_zero(),
        horizon=1,
        freq=1,
        lags=(2,),
        global_transformer=preprocessing.StandardScaler(),
        windows=4,
        refit=2,
    )
    result = polars_run(panel, **options)
    np.testing.assert_allclose(result.backtest["prediction"], [4, 4, 5.5, 5.5])
    np.testing.assert_allclose(result.fitted.predict()["prediction"], 6.5)
    changed = panel.with_columns(
        y=pl.when(pl.col("ds") == 9).then(129).otherwise(pl.col("y"))
    )
    cv = polars_cv(changed, **options)
    np.testing.assert_allclose(cv["prediction"], [4, 4, 15.5, 15.5])


def test_updates_and_transfer():
    """Keep the same pooled training mean across changes of history."""
    fitted = fit_polars(_data(), _zero(), max_history=10, **_options())
    fitted.update(_data(24, 27, shift=200))
    other = fitted.transfer(_data(end=27, name="B", shift=-100))
    for model in (fitted, other):
        np.testing.assert_allclose(model.predict()["prediction"], 18.5)


def test_feedback_in_original_units():
    """Transform callback edits before feeding the next recursive lag."""
    model = fit_polars(
        _data(),
        {"trend": LinearRegression()},
        strategy="recursive",
        **_options(),
    )
    result = model.predict(
        after_predict=lambda f: f.with_columns(
            prediction=pl.col("prediction") + 10
        )
    )
    np.testing.assert_allclose(result["prediction"], [34, 56])


@pytest.mark.parametrize(
    "scaler",
    [
        preprocessing.StandardScaler(),
        preprocessing.RobustScaler(),
        preprocessing.MinMaxScaler(feature_range=(-2, 2)),
    ],
)
def test_restored_parameters(tmp_path, scaler):
    """Check saved scalers survive updates and transfers to new series."""
    options = _options()
    options["global_transformer"] = scaler
    fitted = fit_polars(_data(), **options)
    path = tmp_path / "f.falak"
    fitted.save(path)
    loaded = load_polars(path)
    assert fitted.predict().equals(loaded.predict())
    for obj in (loaded, fitted):
        obj.update(_data(24, 27, shift=200))
    assert fitted.predict().equals(loaded.predict())
    other = _data(end=27, name="B", shift=50)
    moved = fitted.transfer(other)
    moved.save(path)
    assert moved.predict().equals(load_polars(path).predict())


@pytest.mark.parametrize(
    "conflict",
    [
        dict(scale=True),
        dict(freeze_scale=True, scale=True),
        dict(log1p=True),
        dict(boxcox=True),
        dict(differences=(1,)),
        dict(differences="auto"),
        dict(global_transformer=object()),
    ],
)
def test_invalid_combination(conflict):
    """Reject missing protocols and mixed local and global transforms."""
    with pytest.raises(ValueError, match="global_transformer"):
        fit_polars(_data(), **dict(_options(), **conflict))


def test_custom_transform(tmp_path):
    """Allow invertible custom transforms in memory and disallow saving them."""
    options = _options()
    options["global_transformer"] = preprocessing.FunctionTransformer(
        func=np.log1p, inverse_func=np.expm1
    )
    fitted = fit_polars(_data(), **options)
    del options["global_transformer"]
    local = fit_polars(_data(), log1p=True, **options)
    np.testing.assert_allclose(
        fitted.predict()["prediction"], local.predict()["prediction"]
    )
    with pytest.raises(ValueError, match="Unsupported global"):
        fitted.save(tmp_path / "custom.falak", data_only=True)


@pytest.mark.parametrize(
    "invalid",
    [None, {"kind": "unknown", "values": []}, {"kind": "robust", "values": {}}],
)
def test_bad_archive(tmp_path, invalid):
    """Reject malformed affine transform metadata with a correct checksum."""
    path = tmp_path / "bad.falak"
    fit_polars(_data(), **_options()).save(path)
    block, payload = polars_archive.read(path)
    meta = json.loads(block)
    meta["plan"]["targets"]["global_transformer"] = invalid
    polars_archive.write(path, json.dumps(meta).encode("ascii"), payload)
    with pytest.raises(ValueError, match="archive"):
        load_polars(path)
