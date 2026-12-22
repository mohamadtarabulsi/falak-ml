# SPDX-License-Identifier: SUL-1.0
"""Exercise release-aware target transforms and path restoration in Polars."""

import numpy as np
import pytest
from sklearn import base, linear_model, preprocessing

from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


class _Level(base.BaseEstimator):
    """Return a fixed prediction on the scale seen by the regressor."""

    def __init__(self, level=0.0):
        self.level = level

    def fit(self, x, y):
        self.features = x
        self.targets = y
        return self

    def predict(self, x):
        return np.full(len(x), self.level)


def _panel(size=24):
    return pl.DataFrame(
        [
            {"unique_id": uid, "ds": i, "y": float(uid * i**2)}
            for uid in (2, 1)
            for i in range(uid, size)
        ]
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
@pytest.mark.parametrize("scale", [False, True, "robust", "minmax"])
def test_restore_paths(strategy, scale):
    """Repeated differences make a quadratic exact for all three strategies."""
    result = polars_run(
        _panel(),
        {"ols": linear_model.LinearRegression()},
        freq=1,
        horizon=[1, 5],
        windows=3,
        step=2,
        refit=False,
        max_history=14,
        lags=[1],
        differences=[1, 3],
        scale=scale,
        strategy=strategy,
    )
    assert result.leaderboard["mae"][0] == pytest.approx(0)
    assert result.future["prediction"].to_list() == pytest.approx(
        [24**2, 28**2, 2 * 24**2, 2 * 28**2]
    )
    assert result.fitted.make_future_dataframe().height == 10


@pytest.mark.parametrize(
    ("scale", "center", "spread"),
    [
        (True, 4, np.std([1, 1, 2, 3, 13])),
        ("standard", 4, np.std([1, 1, 2, 3, 13])),
        ("robust", 2, 2),
        ("minmax", 1, 12),
    ],
)
def test_scale(scale, center, spread):
    """Estimate scale independently for each ID, then invert by model."""
    rows = pl.DataFrame({"ds": range(5), "y": [1, 1, 2, 3, 13]})
    data = pl.concat(
        [
            rows.with_columns(unique_id=pl.lit(uid), y=pl.col("y") * uid)
            for uid in (2, 1)
        ]
    )
    model = fit_polars(
        data,
        {"plus": _Level(1), "minus": _Level(-1)},
        freq=1,
        horizon=[2],
        lags=[1],
        scale=scale,
    )
    predicted = model.predict()
    expected = [
        factor * (center + direction * spread)
        for direction in (-1, 1)
        for factor in (1, 2)
    ]
    np.testing.assert_allclose(predicted["prediction"], expected)
    assert model.make_future_dataframe().height == 2
    subset = model.subset([2])
    assert subset.predict().equals(predicted.filter(pl.col("unique_id") == "2"))


def test_transform_state():
    """Keep raw observations for updates, transfer and resumption."""
    data = _panel().with_columns(y=(pl.col("y") ** 0.5 / 10).exp() - 1)
    fitted = fit_polars(
        data,
        freq=1,
        horizon=3,
        differences=1,
        log1p=True,
        lags=[1],
        max_history=12,
        scale="standard",
    ).subset([1])
    before = fitted.predict()
    assert before["prediction"].to_list() == pytest.approx(
        np.expm1(np.arange(24, 27) / 10)
    )
    saved = fitted.checkpoint()
    assert saved.height == 12
    assert saved["y"][-1] == pytest.approx(np.expm1(2.3))
    new = pl.DataFrame(
        {"unique_id": [1], "ds": [24], "y": [float(np.expm1(2.4))]}
    )
    fitted.update(new)
    assert fitted.predict()["prediction"].to_list() == pytest.approx(
        np.expm1(np.arange(25, 28) / 10)
    )
    assert fitted.resume(saved).predict().equals(before)
    unseen = data.filter(pl.col("unique_id") == 1).with_columns(
        unique_id=pl.lit("new"), y=(pl.col("y") + 1) * 3 - 1
    )
    forecast = fitted.transfer(unseen).predict()
    np.testing.assert_allclose(
        forecast["prediction"], 3 * np.exp(np.arange(24, 27) / 10) - 1
    )


def test_delayed_label():
    """Neither normalization nor training may see an unreleased label."""
    raw = pl.DataFrame(
        {
            "ds": range(9),
            "y": [1, 2, 4, -100, 8, 10, 18, 19, 25],
            "available_at": [0, 1, 2, 9, 4, 5, 6, 7, 8],
        }
    )
    model = fit_polars(
        raw,
        {"level": _Level()},
        freq=1,
        horizon=1,
        differences=1,
        scale=True,
        lags=[1],
    )
    # Changes at dates 3 and 4 both depend on the unreleased value.
    expected = 25 + np.mean([1, 2, 2, 8, 1, 6])
    assert model.predict()["prediction"][0] == pytest.approx(expected)
    assert len(model.estimators["level"][1].targets) == 4
    fit_polars(raw, freq=1, horizon=1, log1p=True, lags=[1])


def test_historical_feature_dates():
    """Use the later release of both observations for a difference."""
    raw = pl.DataFrame(
        {
            "ds": range(8),
            "y": [1, 2, 4, 15, 8, 10, 18, 19],
            "available_at": [0, 1, 2, 5, 4, 5, 6, 7],
        }
    )
    model = fit_polars(
        raw,
        {"level": _Level()},
        freq=1,
        horizon=1,
        differences=1,
        lags=[1],
    )
    estimator = model.estimators["level"][1]
    np.testing.assert_array_equal(estimator.features[:, 0], [1, 2, 2, 8])
    np.testing.assert_array_equal(estimator.targets, [2, 11, 8, 1])

    fresh = fit_polars(
        raw.with_columns(traffic=pl.col("ds")),
        {"level": _Level()},
        freq=1,
        horizon=1,
        differences=1,
        lags=[3],
        past=["traffic"],
    )
    np.testing.assert_array_equal(
        fresh.estimators["level"][1].features[:, 1], [4, 5, 6]
    )


def test_sparse_plan():
    """Differencing needs the known features of omitted dates too."""
    history = _panel().with_columns(promo=pl.lit(1), known_at=pl.lit(-1))
    fitted = fit_polars(
        history,
        {"zero": _Level()},
        freq=1,
        horizon=[2, 4],
        differences=[1, 1],
        known=["promo"],
        lags=[1],
    )
    plan = fitted.make_future_dataframe().with_columns(
        promo=pl.lit(1), known_at=pl.lit(23)
    )
    assert plan.height == 8
    sparse_plan = plan.filter(pl.col("ds").is_in([25, 27]))
    with pytest.raises(ValueError, match="exactly"):
        fitted.predict(sparse_plan)
    np.testing.assert_array_equal(
        fitted.predict(plan)["prediction"],
        [
            23**2 + 45 * 2,
            23**2 + 45 * 4,
            2 * (23**2 + 45 * 2),
            2 * (23**2 + 45 * 4),
        ],
    )


def test_unknown_anchor():
    """Inversion requires each final level even if its lag is unused."""
    data = _panel().with_columns(
        available_at=pl.when(pl.col("ds") == 22).then(24).otherwise("ds")
    )
    with pytest.raises(ValueError, match="released final"):
        fit_polars(data, freq=1, horizon=1, differences=2, lags=[3])


@pytest.mark.parametrize(
    "options",
    [
        {"scale": "unit"},
        {"scale": 1},
        {"log1p": "yes"},
        {"differences": True},
        {"differences": 0},
        {"differences": [2, -1]},
        {"differences": "bogus"},
        {"differences": 23},
        {"differences": [4, 4], "max_history": 8},
        {"differences": np.ones((1, 1), dtype=int)},
        {"log1p": True, "boxcox": True},
        {"freeze_scale": True},
        {"freeze_scale": 1, "scale": True},
        {"global_transformer": object()},
        {
            "global_transformer": preprocessing.StandardScaler(),
            "scale": True,
        },
        {"target_transforms": ["log1p"], "log1p": True},
    ],
)
def test_invalid_transforms(options):
    with pytest.raises(ValueError):
        fit_polars(_panel(), freq=1, horizon=1, **options)


def test_numeric_range():
    """Reject an invalid log before fit or a failed inverse at prediction."""
    data = _panel().with_columns(y=pl.lit(-1))
    with pytest.raises(ValueError, match="above -1"):
        fit_polars(data, freq=1, horizon=1, log1p=True)
    model = fit_polars(
        _panel(), {"large": _Level(800)}, freq=1, horizon=1, log1p=True
    )
    with pytest.raises(ValueError, match="Inverse transform"):
        model.predict()
