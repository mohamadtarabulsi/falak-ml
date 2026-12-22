# SPDX-License-Identifier: SUL-1.0
"""Many groups blended at once must match each group blended alone."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml import forecast
from falak_ml.forecast import automatic

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")

_OWN = ("unique_id", "horizon")


def _series(seed, name, scale, delayed=False):
    """Steps on a grid, so that some candidate blends tie exactly."""
    rng = np.random.default_rng(seed)
    size = 40
    return pl.DataFrame(
        {
            "unique_id": name,
            "ds": range(size),
            "y": np.round(rng.normal(size=size) * 2 + seed % 3) / 2 * scale,
            "available_at": np.arange(size) + delayed,
        }
    )


def _blend(data, horizon, scale=1.0, models=5, **options):
    levels = np.linspace(-1.5, 2.5, models) * scale
    run = forecast.polars_run(
        data,
        {
            f"m{index:02d}": DummyRegressor(strategy="constant", constant=level)
            for index, level in enumerate(levels)
        },
        freq=1,
        horizon=horizon,
        windows=9,
        step=1,
        lags=(6,),
        refit=False,
        **options,
    )
    return run.blend(by=_OWN)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"metric": "rmse"},
        {"metric": "smape", "models": 9},
        {"metric": "wape"},
        {"direction": True},
        {"metric": "rmse", "direction_penalty": 2},
        {"horizon_weight": (2.0,)},
        # Sums of these values overflow a double.
        {"scale": 2e307},
    ],
    ids=str,
)
def test_together_or_alone(options):
    """One series and lead has a single group, which takes the plain search."""
    scale = options.get("scale", 1.0)
    parts = [_series(seed, f"s{seed}", scale, seed == 2) for seed in range(4)]
    together = _blend(pl.concat(parts), (1,), **options)
    assert together.weights["cold_start"].any()
    for part in parts:
        name = part["unique_id"][0]
        alone = _blend(part, (1,), **options)
        for table in ("weights", "backtest", "future"):
            testing.assert_frame_equal(
                getattr(together, table).filter(unique_id=name),
                getattr(alone, table),
                rel_tol=1e-15,
                abs_tol=0,
            )


def test_equal_groups_need_no_search_of_their_own(monkeypatch):
    """The search for one group took most of the time on many series."""

    def refuse(*args):
        raise AssertionError(f"Searched {len(args[1])} outcomes alone")

    monkeypatch.setattr(automatic, "select_weights", refuse)
    data = pl.concat([_series(seed, f"s{seed}", 1.0) for seed in range(4)])
    assert not _blend(data, (1, 2)).weights["cold_start"].all()


def test_missing_outcomes_change_only_their_own_group():
    """Groups with different numbers of outcomes keep their own rows."""
    parts = [_series(seed, f"s{seed}", 1.0) for seed in range(4)]
    full = _blend(pl.concat(parts), (1, 2))
    late = parts[1].with_columns(available_at=pl.col("ds") + 3)
    data = pl.concat([parts[0], late, *parts[2:]])
    changed = _blend(data, (1, 2))
    others = pl.col("unique_id") != "s1"
    testing.assert_frame_equal(
        changed.weights.filter(others), full.weights.filter(others)
    )
    counts = changed.weights.filter(~others)["n_train"].max()
    assert counts < full.weights["n_train"].max()
