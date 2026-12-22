# SPDX-License-Identifier: SUL-1.0
"""Shared reference checks for worker-resident pooled feature caches."""

import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _ridge_preprocessing as prep
from tests import test_forecast_ray_pooled as cases

EXPANDING = dict(
    rolling=(3,),
    seasonal=((3, 2),),
    offset=2,
    ewm=0.2,
    expanding=True,
    statistics=("mean", "std", "max"),
)
QUANTILES = dict(
    rolling=(4,), seasonal=((4, 2),), quantiles=(0.1, 0.9), offset=2
)
DESIGNS = [
    ("recursive", None),
    ("stacked", None),
    ("direct", None),
    ("recursive", EXPANDING),
    ("direct", QUANTILES),
]


def inputs(strategy, features=None):
    """Makes staggered series with late labels, weights and covariates."""
    parts = [
        cases._frame(i)  # pylint: disable=protected-access
        for i in (4, 1, 3, 2)
    ]
    args = dict(
        known=("promo",),
        static=("stores",),
        horizon=3,
        sample_weight="weight",
        past=() if strategy == "recursive" else ("sales",),
    )
    options = dict(strategy=strategy, scale=strategy != "direct")
    frame = pd.concat(parts, ignore_index=True)
    build = forecast.lag_regression if features else forecast.regression
    recipe = (
        dict(differences=(1, 3), log1p=True) if features is QUANTILES else {}
    )
    model = build(
        linear_model.Ridge(alpha=1.0, solver="svd"),
        **options,
        **(features or {}),
    )
    if recipe:
        model = forecast.transform(model, **recipe)
    local = forecast.preprocess_regression(frame, model, **args)
    return (
        parts,
        local,
        dict(
            as_of="2026-04-01",
            lag_features=features,
            **args,
            **options,
            **recipe,
        ),
    )


def ordered(frame):
    """Normalizes Spark timestamps and partition order for comparison."""
    for column in ("ds", "origin"):
        frame[column] = frame[column].astype("datetime64[ns]")
    return frame.sort_values(["unique_id", "ds", "horizon"], ignore_index=True)


def compare(cache, rows, local, parts, tmp_path):
    """Checks inspection, weighted penalty replacement and fresh lag state."""
    assert cache.feature_names == local.feature_names
    pd.testing.assert_frame_equal(
        ordered(rows), ordered(local.to_frame()), check_dtype=False
    )
    with pytest.raises(ValueError, match="alpha"):
        cache.fit(alpha=0)
    base = cache.fit()
    path = tmp_path / "ridge.falak"
    forecast.save_regression(base, path)
    base = forecast.load_regression(path)
    alternative = cache.fit(alpha=12)
    cache.close()
    with pytest.raises(ValueError, match="closed"):
        cache.fit()
    frame = pd.concat(parts, ignore_index=True)
    update = frame.loc[frame.ds == "2026-03-31"].assign(
        ds="2026-04-01", available_at="2026-04-01"
    )
    for actual, alpha in ((base, 1.0), (alternative, 12)):
        expected = local.fit(linear_model.Ridge(alpha=alpha, solver="svd"))
        assert (
            cache.training_rows
            == actual.training_rows
            == expected.training_rows
        )
        future = expected.make_future_dataframe().assign(
            promo=1, known_at="2026-03-31"
        )
        pd.testing.assert_frame_equal(
            actual.predict(future=future),
            expected.predict(future=future),
            rtol=1e-9,
            atol=1e-9,
        )
        updated = expected.update(update)
        future = updated.make_future_dataframe().assign(
            promo=2, known_at="2026-04-01"
        )
        pd.testing.assert_frame_equal(
            actual.update(update).predict(future=future),
            updated.predict(future=future),
            rtol=1e-9,
            atol=1e-9,
        )


def test_aggregate_validation():
    """Checks that no invalid prepared pool can be exposed for refitting."""
    parts, _, options = inputs("direct")
    recipe = pooled.recipe(**options)
    _, summary = prep.prepare(parts[0], recipe)
    with pytest.raises(ValueError, match="Duplicate series"):
        prep.checked(pooled.merge(summary, summary), "Ray")
    with pytest.raises(ValueError, match="at least one"):
        prep.checked(None, "Spark")


@pytest.mark.parametrize(
    "settings, error, message",
    [
        ({"differences": 0}, ValueError, "differences"),
        ({"differences": "auto"}, ValueError, "fixed"),
        ({"log1p": 1}, ValueError, "log1p"),
        ({"lag_features": 7}, TypeError, "mapping"),
        ({"lag_features": {}}, ValueError, "at least one"),
        ({"lag_features": {"lags": (1,)}}, ValueError, "Unknown"),
        ({"lag_features": EXPANDING, "windows": (2,)}, ValueError, "windows"),
        ({"lag_features": EXPANDING, "ewm": ()}, ValueError, "ewm"),
        ({"lag_features": dict(EXPANDING, offset=0)}, ValueError, "offset"),
        (
            {"lag_features": dict(QUANTILES, expanding=True)},
            ValueError,
            "fixed windows",
        ),
    ],
)
def test_bad_lag_features(settings, error, message):
    """Invalid or ambiguous options fail before any workers start."""
    with pytest.raises(error, match=message):
        pooled.recipe(**settings)


def check_workers(fit, predict, tmp_path):
    """Checks fresh and frozen pooled predictions across a release gap."""
    parts, _, _ = inputs("recursive")
    train = [
        part[["unique_id", "ds", "y", "available_at"]].copy() for part in parts
    ]
    recipe = dict(differences=(1, 3), log1p=True)
    spec = forecast.transform(
        forecast.lag_regression(
            linear_model.Ridge(solver="svd"), scale=True, **EXPANDING
        ),
        **recipe,
    )
    model = fit(
        train, as_of="2026-04-01", horizon=3, lag_features=EXPANDING, **recipe
    )
    local = forecast.fit_regression(
        pd.concat(train, ignore_index=True),
        spec,
        horizon=3,
    )
    path = tmp_path / "fitted.falak"
    forecast.save_regression(model, path)
    restored = forecast.load_regression(path)
    pd.testing.assert_frame_equal(
        restored.predict(), local.predict(), atol=1e-9, rtol=1e-9
    )
    delayed = []
    for part in train:
        row = part.loc[part.ds == "2026-03-31"].assign(
            ds=pd.Timestamp("2026-04-01"),
            available_at=pd.Timestamp("2026-04-03"),
            y=-1e9,
        )
        delayed.append(pd.concat([part, row], ignore_index=True))
    # A fresh fit reconstructs the new delay at every training origin.
    # Frozen coefficients still reflect the original publication schedule.
    panel = pd.concat(delayed, ignore_index=True)
    last = panel[panel.ds == "2026-04-01"]
    held = [
        last.assign(ds=day, available_at=day, y=1234)
        for day in pd.date_range("2026-04-02", periods=2)
    ]
    fresh = forecast.regression_backtest(
        pd.concat([panel, *held], ignore_index=True),
        {"ridge": spec},
        horizon=2,
        windows=1,
        level=None,
    ).predictions
    frozen = local.predict().groupby("unique_id").tail(2)
    for opts, target in (
        (dict(lag_features=EXPANDING, **recipe), fresh),
        (dict(fitted=restored), frozen),
    ):
        expected = target.sort_values(["unique_id", "ds"], ignore_index=True)
        rows = predict(delayed, horizon=2, **opts)
        actual = rows.sort_values(["unique_id", "ds"], ignore_index=True)
        assert (actual.bridge == 1).all()
        for name in ("unique_id", "ds", "prediction"):
            pd.testing.assert_series_equal(
                actual[name],
                expected[name],
                check_dtype=False,
                atol=1e-9,
                rtol=1e-9,
            )
