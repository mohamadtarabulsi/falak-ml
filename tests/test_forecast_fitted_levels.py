# SPDX-License-Identifier: SUL-1.0
"""Fitted values of a panel are those of each series on its own."""

import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing
from sklearn.dummy import DummyRegressor

from falak_ml import forecast

pl = pytest.importorskip("polars")

# A constant learns nothing from the other series of a panel.
_NOTHING = DummyRegressor(strategy="constant", constant=0.25)
_KEYS = ["unique_id", "origin", "horizon"]


def _panel() -> pd.DataFrame:
    """Series of three lengths, of which only two need a difference."""
    parts = []
    for name, count in (("zinc", 41), ("alum", 60), ("lead", 52)):
        days = np.arange(count)
        noise = np.random.default_rng(count).normal(size=count)
        values = 40 + noise if name == "alum" else 40 + days + noise
        dates = pd.date_range(end="2025-03-01", periods=count)
        # Every ninth value of a series arrives five days late.
        late = np.where((days % 9 == 4) & (days < count - 6), 5, 0)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": values,
                    "available_at": dates + pd.to_timedelta(late, "D"),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _alone(data: pd.DataFrame, fit) -> pd.DataFrame:
    """Fits every series by itself and joins the results."""
    parts = [fit(part) for _, part in data.groupby("unique_id")]
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
@pytest.mark.parametrize(
    "options",
    [
        {"differences": "auto"},
        {"differences": (2, 1), "scale": True},
        {"differences": 2, "log1p": True, "scale": "robust"},
        {"boxcox": True, "differences": 1},
        {"steps": [preprocessing.StandardScaler(), 2, 1]},
        {"steps": [3, preprocessing.MinMaxScaler()]},
    ],
)
def test_pandas(options, strategy):
    recipe = forecast.transform(
        forecast.regression(_NOTHING, lags=(1,), strategy=strategy), **options
    )

    def fit(data):
        result = forecast.fit_regression(data, recipe, horizon=6, fitted=True)
        return result.fitted_values()

    data = _panel()
    together = fit(data).sort_values(_KEYS, ignore_index=True)
    alone = _alone(data, fit).sort_values(_KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(together, alone, check_exact=True)
    observed = data.set_index(["unique_id", "ds"])["y"]
    keys = pd.MultiIndex.from_frame(together[["unique_id", "ds"]])
    np.testing.assert_array_equal(together["actual"], observed[keys])


@pytest.mark.parametrize(
    "options",
    [{"differences": (2, 1)}, {"differences": 2, "scale": True}],
)
def test_polars(options):
    def fit(data):
        result = forecast.fit_polars(
            pl.from_pandas(data),
            {
                "b": _NOTHING,
                "a": DummyRegressor(strategy="constant", constant=1),
            },
            horizon=6,
            lags=(1,),
            fitted=True,
            **options,
        )
        return result.fitted_values().to_pandas()

    data = _panel().drop(columns="available_at")
    keys = ["model", *_KEYS]
    together = fit(data).sort_values(keys, ignore_index=True)
    alone = _alone(data, fit).sort_values(keys, ignore_index=True)
    pd.testing.assert_frame_equal(together, alone, check_exact=True)
    counts = together.groupby(["model", "unique_id"])["horizon"].max()
    assert counts.eq(6).all()


def test_polars_paths_end_at_the_first_missing_step():
    """A plan published too late ends its path, later steps included."""
    data = _panel().drop(columns="available_at").assign(price=1.0)
    data["known_at"] = data["ds"] - pd.Timedelta(30, "D")
    late = data["ds"] == pd.Timestamp("2025-02-20")
    data.loc[late, "known_at"] = pd.Timestamp("2025-02-18")
    rows = (
        forecast.fit_polars(
            pl.from_pandas(data),
            {"a": _NOTHING},
            horizon=6,
            lags=(1,),
            known=["price"],
            differences=1,
            fitted=True,
        )
        .fitted_values()
        .to_pandas()
    )
    steps = rows.groupby("origin")["horizon"].agg(["max", "count"])
    steps = steps.loc["2025-02-13":"2025-02-21"]
    # Origins of the 19th and later knew the plan of the 20th in time.
    assert steps["max"].to_list() == [6, 6, 5, 4, 3, 2, 6, 6, 6]
    assert (steps["count"] == 3 * steps["max"]).all()
