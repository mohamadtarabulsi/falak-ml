# SPDX-License-Identifier: SUL-1.0
"""Blend weights that series share until their own outcomes say otherwise."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from falak_ml import forecast

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")

_OWN = ("unique_id", "horizon")


def _noise(seed, centers, size=60):
    """Unpredictable series around one center each."""
    rng = np.random.default_rng(seed)
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "unique_id": f"s{i:02d}",
                    "ds": range(size),
                    "y": center + rng.normal(0, 3, size),
                }
            )
            for i, center in enumerate(centers)
        ]
    )


def _run(data, windows, horizon=(1, 2), models=None, **kwargs):
    constants = {
        name: DummyRegressor(strategy="constant", constant=value)
        for name, value in (("low", -2.0), ("middle", 0.5), ("high", 2.0))
    }
    return forecast.polars_run(
        data,
        models or constants,
        freq=1,
        horizon=horizon,
        windows=windows,
        step=1,
        lags=(1,),
        refit=False,
        **kwargs,
    )


def _error(result, center):
    return (result.future["prediction"] - center).abs().mean()


def _search(points, actual, size):
    """Adds one model per round and keeps the best round, in plain loops."""
    counts = [0] * len(points[0])
    best, chosen = np.inf, None
    for _ in range(size):
        losses = []
        for extra in range(len(counts)):
            trial = [c + (i == extra) for i, c in enumerate(counts)]
            losses.append(_loss(points, actual, trial))
        winner = int(np.argmin(losses))
        counts[winner] += 1
        if losses[winner] < best:
            best, chosen = losses[winner], list(counts)
    return chosen


def _loss(points, actual, weights):
    total = sum(weights)
    return np.mean(
        [
            abs(y - sum(w * p for w, p in zip(weights, row)) / total)
            for row, y in zip(points, actual)
        ]
    )


def _reference(rows, origins, size=16, minimum=3):
    """The guide's rule, one target at a time.

    `rows` holds (series, lead, origin, release, actual, point per model).
    """
    keys = sorted({row[:2] for row in rows})
    blends = {pull: [] for pull in (None, 8, 0)}
    result = {}
    for origin in origins:
        seen = [row for row in rows if row[3] < origin]
        ready = len(seen) >= minimum
        shared = [1] * 3
        if ready:
            shared = _search([r[5] for r in seen], [r[4] for r in seen], size)
        whole = np.array(shared) / sum(shared)
        losses = [
            (
                np.mean(
                    [abs(y - p) for release, y, p in past if release < origin]
                )
                if ready
                else 0.0
            )
            for past in blends.values()
        ]
        pull = list(blends)[int(np.argmin(losses))]
        for key in keys:
            mine = [row for row in seen if row[:2] == key]
            weights = dict.fromkeys(blends, whole)
            if len(mine) >= minimum:
                own = _search([r[5] for r in mine], [r[4] for r in mine], size)
                own = np.array(own) / sum(own)
                for amount in (8, 0):
                    weights[amount] = (len(mine) * own + amount * whole) / (
                        len(mine) + amount
                    )
            result[key, origin] = weights[pull]
            for row in rows:
                if row[:3] == (*key, origin):
                    for amount, past in blends.items():
                        point = float(np.dot(weights[amount], row[5]))
                        past.append((row[3], row[4], point))
    return result


@pytest.mark.parametrize("centers", [(0.0,) * 4, (-1.5, 0.0, 1.0, 2.5)])
def test_matches_a_plain_loop(centers):
    """Weights at every origin follow the documented rule."""
    # Ties between models would let rounding decide, so none are constant.
    models = {
        "line": Ridge(),
        "near": KNeighborsRegressor(3),
        "far": KNeighborsRegressor(20),
    }
    run = _run(_noise(5, centers), windows=9, models=models)
    result = run.blend()
    models = result.weights["model"].unique(maintain_order=True).to_list()
    wide = run.backtest.pivot(
        on="model",
        index=["unique_id", "horizon", "origin", "available_at", "y"],
        values="prediction",
    )
    rows = [
        (*row[:5], row[5:])
        for row in wide.select(
            "unique_id", "horizon", "origin", "available_at", "y", *models
        ).iter_rows()
    ]
    origins = sorted(result.weights["origin"].unique())
    assert origins == [*range(50, 59), 60]
    expected = _reference(rows, origins)
    for key, group in result.weights.group_by("unique_id", "horizon", "origin"):
        np.testing.assert_allclose(
            group["weight"], expected[key[:2], key[2]], atol=1e-12
        )


def test_similar_series_share_what_few_outcomes_show():
    """Four outcomes per series are too few for weights of their own."""
    shared, own, pooled = [], [], []
    for seed in range(4):
        run = _run(_noise(seed, [0.0] * 40), windows=5)
        shared.append(_error(run.blend(), 0.0))
        own.append(_error(run.blend(by=_OWN), 0.0))
        pooled.append(_error(run.blend(by=()), 0.0))
    assert np.mean(shared) < 0.5 * np.mean(own)
    assert np.mean(shared) < np.mean(pooled) + 0.1


def test_different_series_get_their_own_weights():
    """Sharing stops once separate weights have forecast better."""
    run = _run(_noise(2, [-2.0, 2.0] * 6), windows=12)
    result = run.blend()
    testing.assert_frame_equal(result.future, run.blend(by=_OWN).future)
    assert _error(run.blend(by=()), 0.0) < 1
    assert result.future["prediction"].to_numpy().reshape(12, 2)[::2].max() < 0


def test_leads_without_a_score_follow_the_others(tmp_path):
    """A lead the ranking ignores has no outcomes, so it uses the panel's."""
    options = {"horizon": (1, 3), "horizon_weight": (1.0, 0, 0)}
    run = _run(_noise(4, [2.0, 2.0]), windows=12, **options)
    result = run.blend(level=0.5)
    last = result.weights.filter(pl.col("origin") == 60, pl.col("horizon") == 3)
    assert last["cold_start"].all() and last["n_train"].sum() == 0
    whole = run.blend(by=()).weights.filter(pl.col("origin") == 60)
    assert last["weight"].to_list() == whole["weight"].to_list() * 2
    path = tmp_path / "shared.falak"
    result.deploy().save(path)
    restored = forecast.PolarsRun.load_blend(path, trusted=True)
    testing.assert_frame_equal(restored.predict(), result.future)
