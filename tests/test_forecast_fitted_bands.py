# SPDX-License-Identifier: SUL-1.0
"""Check pandas fitted values against paths written as plain loops."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _polars_bands

KEYS = ["unique_id", "ds", "origin", "horizon"]


def _history():
    rng = np.random.default_rng(3)
    parts = [
        pd.DataFrame(
            {
                "unique_id": key,
                "ds": pd.date_range(end="2024-03-31", periods=size),
                "y": base + rng.normal(0, 2, size).cumsum(),
            }
        )
        for key, base, size in (("a", 50, 40), ("b", 90, 31))
    ]
    return pd.concat(parts, ignore_index=True)


def _fit(strategy, horizon=3, fitted=True):
    model = forecast.regression(
        linear_model.LinearRegression(),
        strategy=strategy,
        lags=(1, 7),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    model = forecast.transform(model, log1p=True, differences=1, scale=True)
    return forecast.fit_regression(
        _history(), model, horizon=horizon, fitted=fitted
    )


def _loop(leads):
    """Direct least squares, adding the predicted changes of every path."""
    rows, panels = [], {}
    for key, part in _history().groupby("unique_id"):
        level = np.log1p(part["y"].to_numpy())
        change = np.r_[np.nan, np.diff(level)]
        center, spread = np.nanmean(change), np.nanstd(change)
        panels[key] = (part, level, (change - center) / spread, center, spread)
    paths = {}
    for lead in range(1, max(leads) + 1):
        origins = [
            (key, origin)
            for key, (part, *_) in panels.items()
            for origin in range(8, len(part) - lead + 1)
        ]
        design = [
            [1, panels[key][2][o - 1], panels[key][2][o - 7]]
            for key, o in origins
        ]
        target = [panels[key][2][o + lead - 1] for key, o in origins]
        weights = np.linalg.lstsq(np.array(design), target, rcond=None)[0]
        for (key, origin), inputs in zip(origins, design, strict=True):
            part, level, _, center, spread = panels[key]
            start = paths.get((key, origin), level[origin - 1])
            path = start + np.dot(weights, inputs) * spread + center
            paths[key, origin] = path
            dates = part["ds"].tolist()
            rows.append(
                {
                    "unique_id": key,
                    "ds": dates[origin + lead - 1],
                    "origin": dates[origin],
                    "horizon": lead,
                    "actual": part["y"].tolist()[origin + lead - 1],
                    "prediction": np.expm1(path),
                }
            )
    table = pd.DataFrame(rows)
    return table[table["horizon"].isin(leads)]


@pytest.mark.parametrize(
    ("trained", "horizon", "leads"),
    [
        (3, None, [1, 2, 3]),
        (3, 2, [1, 2]),
        ([1, 3], None, [1, 3]),
        (3, [3], [3]),
    ],
)
def test_direct_paths(trained, horizon, leads):
    """Every lead starts from values before its own origin."""
    rows = _fit("direct", trained).fitted_values(horizon=horizon)
    both = _loop(leads).merge(rows, on=KEYS, how="outer", validate="1:1")
    assert len(both) == len(rows)
    np.testing.assert_allclose(both["prediction_x"], both["prediction_y"])
    np.testing.assert_allclose(both["actual_x"], both["actual_y"])


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_bands(strategy):
    """The width follows the sample deviation of one series and lead."""
    model = _fit(strategy, fitted=3 if strategy == "recursive" else True)
    plain = model.fitted_values()
    rows = model.fitted_values(levels=[0.9, 0.5])
    assert rows["level"].tolist() == [0.9, 0.5] * len(plain)
    for level, factor in ((0.9, 1.6448536269514722), (0.5, 0.6744897501960817)):
        part = rows[rows["level"] == level].reset_index(drop=True)
        pd.testing.assert_frame_equal(part[plain.columns], plain)
        for _, group in part.groupby(["unique_id", "horizon"]):
            errors = (group["actual"] - group["prediction"]).tolist()
            mean = sum(errors) / len(errors)
            spread = sum((e - mean) ** 2 for e in errors) / (len(errors) - 1)
            width = factor * spread**0.5
            assert set(group["n_residuals"]) == {len(errors)}
            np.testing.assert_allclose(
                group["upper"], group["prediction"] + width
            )
            np.testing.assert_allclose(
                group["lower"], group["prediction"] - width
            )
    chosen = model.fitted_values(horizon=[2], levels=[0.9])
    pd.testing.assert_frame_equal(
        chosen,
        rows[(rows["horizon"] == 2) & (rows["level"] == 0.9)].reset_index(
            drop=True
        ),
    )


def test_same_as_polars():
    """Both engines return the same columns, rows and bands."""
    pl = pytest.importorskip("polars")
    options = {"horizon": 3, "fitted": True}
    table = forecast.fit_polars(
        pl.from_pandas(_history()),
        {"ridge": linear_model.LinearRegression()},
        lags=(1, 7),
        log1p=True,
        differences=1,
        scale=True,
        **options,
    ).fitted_values(horizon=[1, 3], levels=[0.8])
    rows = _fit("direct").fitted_values(horizon=[1, 3], levels=[0.8])
    order = [*KEYS, "level"]
    left = table.to_pandas().drop(columns="model").sort_values(order)
    right = rows.sort_values(order)
    pd.testing.assert_frame_equal(
        left[rows.columns].reset_index(drop=True),
        right.reset_index(drop=True),
        check_dtype=False,
    )


def test_limits():
    """One residual has no spread, and absent leads or levels fail."""
    model = _fit("direct", [1, 3])
    for horizon in (4, [2], [3, 1], [], 0, True, "2"):
        with pytest.raises(ValueError):
            model.fitted_values(horizon=horizon)
    with pytest.raises(ValueError, match="exceeds the fitted values"):
        _fit("recursive").fitted_values(horizon=2)
    for levels in ([], [1], [0.5, 0.5], 0.9):
        with pytest.raises(ValueError, match="levels"):
            model.fitted_values(levels=levels)
    one = pd.DataFrame(
        {"unique_id": ["a"], "horizon": 1, "actual": 1.0, "prediction": 0.0}
    )
    rows = _polars_bands.in_pandas(one, None, [0.9])
    assert rows["n_residuals"].tolist() == [1]
    assert rows[["residual_scale", "lower", "upper"]].isna().all(axis=None)
    two = pd.concat([one, one.assign(actual=-1.0)], ignore_index=True)
    two["actual"] *= 1e200
    rows = _polars_bands.in_pandas(two, None, [0.9])
    np.testing.assert_allclose(rows["residual_scale"], 2**0.5 * 1e200)
    two["actual"] *= 1.5e108
    with pytest.raises(ValueError, match="exceed"):
        _polars_bands.in_pandas(two, None, [0.9])
