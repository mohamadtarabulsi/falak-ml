# SPDX-License-Identifier: SUL-1.0
"""Exercise portable predictions, updates and transfer after round trips."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import tree

from falak_ml.forecast import persistence
from falak_ml.forecast.fitted import fit_regression
from falak_ml.forecast.pooled_lags import lag_regression
from falak_ml.forecast.regression import regression


def _series(key, count=50, end="2025-01-31"):
    """Make a daily series with two static categories and varying inputs."""
    random = np.random.default_rng(key)
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range(end=end, periods=count),
            "y": random.normal(10 * key, 2, count),
            "price": random.uniform(1, 3, count),
            "known_at": "2024-01-01",
            "stock": random.uniform(5, 20, count),
            "size": key + 3,
            "region": "東" if key % 2 else "west",
            "category": key % 2,
        }
    )


def _fit(strategy):
    model = regression(
        strategy=strategy,
        lags=(1, 3),
        windows=(2, 4),
        ewm=(0.8, 0.2),
    )
    return fit_regression(
        pd.concat([_series(1), _series(2, 41)]),
        model,
        horizon=4 if strategy == "recursive" else [1, 3, 7],
        known=["price"],
        static=["size"],
        categorical=["region", "category"],
        past=[] if strategy == "recursive" else ["stock"],
    )


def _compare(original, restored):
    assert original.origin == restored.origin
    assert original.categories == restored.categories
    assert original.training_rows == restored.training_rows
    future = original.make_future_dataframe().assign(
        price=lambda df: df["ds"].dt.day / 10 + 1, known_at="2025-01-31"
    )
    pd.testing.assert_frame_equal(
        original.predict(future=future),
        restored.predict(future=future),
        check_exact=True,
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_staggered_updates_categories_and_transfer(tmp_path, strategy):
    model = _fit(strategy)
    path = tmp_path / "model.falak"
    persistence.save_regression(model, path)
    loaded = persistence.load_regression(str(path))
    _compare(model, loaded)

    batch = pd.concat([_series(k, 3, "2025-02-03") for k in (1, 2)])
    model.update(batch)
    loaded.update(batch)
    _compare(model, loaded)
    new = _series(3, end="2025-02-03")
    transferred = model.subset([1]).transfer(new)
    persistence.save_regression(loaded.subset([1]).transfer(new), str(path))
    reloaded = persistence.load_regression(path)
    _compare(transferred, reloaded)
    for reserved in (1, 2, 3):
        with pytest.raises(ValueError, match="new series IDs"):
            reloaded.transfer(_series(reserved, end="2025-02-03"))


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"expanding": True},
        {"expanding": True, "statistics": ["min", "max", "sum"]},
        {
            "rolling": (3,),
            "seasonal": ((7, 2), (4, 3)),
            "expanding": True,
            "ewm": np.float32(0.3),
            "offset": 2,
            "statistics": ("mean", "std", "sum", "min", "max"),
            "scale": True,
        },
        {"rolling": (4,), "statistics": (), "quantiles": (0.1, 0.9)},
        {"seasonal": ((7, 2),), "quantiles": (0.25,)},
        {"expanding": True, "statistics": ("mean", "std")},
    ],
)
def test_rolling_and_expanding_state_after_update(tmp_path, options):
    model = fit_regression(
        pd.concat([_series(1), _series(2, 36)]),
        lag_regression(**options),
        horizon=6,
    )
    path = tmp_path / "model"
    persistence.save_regression(model, path)
    for end in ("2025-02-03", "2025-02-06"):
        restored = persistence.load_regression(path)
        batch = pd.concat([_series(k, 3, end) for k in (1, 2)])
        pd.testing.assert_frame_equal(
            model.update(batch).predict(),
            restored.update(batch).predict(),
            check_exact=True,
        )
        persistence.save_regression(restored, path)


@pytest.mark.parametrize(
    "estimator",
    [
        None,
        linear_model.LinearRegression(fit_intercept=False),
        linear_model.Lasso(),
        linear_model.ElasticNet(),
        pipeline.make_pipeline(
            preprocessing.StandardScaler(with_mean=False), linear_model.Ridge()
        ),
        pipeline.make_pipeline(
            preprocessing.StandardScaler(with_std=False), linear_model.Ridge()
        ),
    ],
)
def test_supported_estimators(tmp_path, estimator):
    path = tmp_path / "weights"
    fitted = fit_regression(
        _series(2),
        regression(estimator, calendar=False, strategy="direct"),
        horizon=3,
    )
    persistence.save_regression(fitted, path)
    result = persistence.load_regression(path)
    pd.testing.assert_frame_equal(
        fitted.predict(), result.predict(), check_exact=True
    )


@pytest.mark.parametrize(
    "model",
    [
        regression(tree.DecisionTreeRegressor()),
        regression(
            pipeline.make_pipeline(
                preprocessing.MinMaxScaler(), linear_model.Ridge()
            )
        ),
        regression(transforms={3: lambda values: values.mean(axis=1)}),
    ],
)
def test_incompatible_models_leave_existing_file_untouched(tmp_path, model):
    path = tmp_path / "weights"
    source = fit_regression(_series(1))
    persistence.save_regression(source, path)
    with pytest.raises(ValueError, match="estimator|Scaler|callable"):
        persistence.save_regression(
            fit_regression(_series(1), model), path, data_only=True
        )
    pd.testing.assert_frame_equal(
        source.predict(), persistence.load_regression(path).predict()
    )
    with pytest.raises(TypeError, match="FittedRegression"):
        persistence.save_regression(model, path)


def test_size_limits_and_cleanup(tmp_path, monkeypatch):
    model = fit_regression(_series(1))
    path = tmp_path / "model"
    for limit in ("_MAX_HEADER", "_MAX_DATA"):
        with monkeypatch.context() as patch:
            patch.setattr(persistence, limit, 0)
            with pytest.raises(ValueError, match="limit"):
                persistence.save_regression(model, path, data_only=True)
    with pytest.raises(OSError):
        persistence.save_regression(model, tmp_path)
    assert not list(tmp_path.iterdir())
