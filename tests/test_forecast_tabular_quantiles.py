# SPDX-License-Identifier: SUL-1.0
"""Cross-checks conditional quantile recipes on published panel histories."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn import base, ensemble

from falak_ml import forecast

_LEVELS = (0.25, 0.75)


def _data(count=40):
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2025-01-01", periods=count),
            "y": np.arange(count, dtype=float),
        }
    )


class _Innovation(base.RegressorMixin, base.BaseEstimator):
    """Uses the latest value plus a known one-step innovation quantile."""

    def __init__(self, level):
        self.level = level

    def fit(self, design, labels):
        assert len(design) == len(labels) > 0
        self.trained_ = True
        return self

    def predict(self, design):
        assert self.trained_
        return design[:, 0] + 4 * (self.level - 0.5)


def _recipe(strategy="recursive", factory=_Innovation, scale=False, **options):
    return forecast.quantile_regression(
        _LEVELS,
        estimator_factory=factory,
        strategy=strategy,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=scale,
        **options,
    )


def _innovations(rng, shape):
    """Normal shocks whose quartiles are minus one and one."""
    return stats.norm.ppf(rng.random(shape)) / stats.norm.ppf(0.75)


def test_recursive_paths_match_independent_random_walk():
    """Each path feeds its own draw back, tails included."""
    data = _data()
    paths = 2000
    seed = 29
    models = {"walk": _recipe(paths=paths, seed=seed)}
    result = forecast.probabilistic(data, models, horizon=5)
    rng = np.random.default_rng(seed)
    draws = _innovations(rng, (5, paths))
    cumulative = draws.cumsum(axis=0)
    expected = np.quantile(cumulative, _LEVELS, axis=1).T
    expected[0] = (-1.0, 1.0)
    np.testing.assert_allclose(
        result["prediction"], data.y.iloc[-1] + expected.ravel()
    )
    pd.testing.assert_frame_equal(
        result, forecast.probabilistic(data, models, horizon=5)
    )


def test_recursive_ranges_widen_like_a_normal_random_walk():
    """The spread after h steps is the one-step spread times root h."""
    result = forecast.probabilistic(
        _data(), {"walk": _recipe(paths=20000)}, horizon=9
    )
    wide = result.pivot(
        index="horizon", columns="quantile", values="prediction"
    )
    width = wide[0.75] - wide[0.25]
    np.testing.assert_allclose(width, 2 * np.sqrt(width.index), rtol=0.03)


@pytest.mark.parametrize("scale,floor", [(False, 0), (True, -1)])
@pytest.mark.parametrize("later", [0, 5])
def test_paths_stop_at_zero_only_if_the_series_was_never_below(
    scale, floor, later
):
    """The floor is each series' own zero, in the units of the model."""
    seen = []

    class _Wide(_Innovation):
        def predict(self, design):
            seen.append(design[:, 0].copy())
            return np.full(len(design), 3 * (self.level - 0.25))

    count = _data().assign(y=[0.0, 1.0] * 20)
    tide = count[later * 2 :].assign(unique_id="tide", y=count.y - 1)
    model = _recipe(factory=_Wide, scale=scale, paths=200)
    forecast.probabilistic(pd.concat([count, tide]), {"wide": model}, horizon=2)
    lowest = seen[-1].reshape(2, -1).min(axis=1)
    assert lowest[0] == floor
    assert lowest[1] < floor - 0.5


def test_each_series_and_path_advances_rolling_features_separately():
    class _Trend(_Innovation):
        def predict(self, design):
            # Columns are mean, standard deviation, custom max and EWM.
            return design[:, [0, 2, 3]].mean(axis=1) + 4 * (self.level - 0.5)

    model = forecast.quantile_regression(
        _LEVELS,
        estimator_factory=_Trend,
        strategy="recursive",
        paths=7,
        seed=73,
        lags=(),
        windows=(3,),
        transforms={2: lambda x: x.max(axis=1)},
        ewm=(0.5,),
        calendar=False,
        scale=False,
    )
    data = _data()
    data = pd.concat([data, data.assign(unique_id="west", y=50 - data.y)])
    result = forecast.probabilistic(data, {"trend": model}, horizon=[2, 4])
    rng = np.random.default_rng(73)
    samples = np.repeat(data.y.to_numpy().reshape(2, 1, -1), 7, axis=1)
    expected = []
    for step in range(1, 5):
        smooth = samples[:, :, 0]
        for observations in samples[:, :, 1:].transpose(2, 0, 1):
            smooth = (smooth + observations) / 2
        mean = samples[:, :, -3:].mean(axis=2)
        peak = samples[:, :, -2:].max(axis=2)
        jitter = _innovations(rng, (2, 7))
        draws = (mean + peak + smooth) / 3 + jitter
        if step in (2, 4):
            expected.append(np.quantile(draws, _LEVELS, axis=1).T)
        samples = np.concatenate((samples, draws[:, :, None]), axis=2)
    ordered = result.sort_values(["horizon", "unique_id", "quantile"])
    np.testing.assert_allclose(ordered.prediction, np.asarray(expected).ravel())


def test_recursive_reorders_shuffled_inputs_and_scales_by_series():
    data = _data()
    other = data.assign(unique_id="second", y=1000 - data.y * 2)
    history = pd.concat([data, other]).sample(frac=1, random_state=6)
    future = pd.concat(
        [
            item.tail(1)[["unique_id", "ds"]].assign(
                ds=data.ds.iloc[-1] + pd.Timedelta(1, "D")
            )
            for item in (data, other)
        ]
    )
    model = forecast.quantile_regression(
        _LEVELS,
        estimator_factory=lambda q: _Innovation(1 - q),
        strategy="recursive",
    )
    result = model(history, future, freq="D")
    assert result["unique_id"].tolist() == ["shop", "shop", "second", "second"]
    expected = []
    for item in (data, other):
        last, change = item.y.iloc[-1], item.y.std(ddof=0)
        expected.extend([last - change, last + change])
    np.testing.assert_allclose(result["prediction"], expected)


def test_stacked_fits_one_estimator_per_level_with_lead_number():
    fits = []

    class _Lead(_Innovation):
        def fit(self, design, labels):
            fits.append(np.unique(design[:, -1]).tolist())
            return super().fit(design, labels)

        def predict(self, design):
            return super().predict(design) + 10 * design[:, -1]

    rows = forecast.probabilistic(
        _data(), {"by_lead": _recipe("stacked", _Lead)}, horizon=[1, 4]
    )
    assert fits == [[1, 2, 3, 4], [1, 2, 3, 4]]
    np.testing.assert_array_equal(rows["prediction"], [48, 50, 78, 80])


def _delayed():
    data = _data()
    return data.assign(
        available_at=data.ds + pd.Timedelta(2, "D"),
        known_at=data.ds - pd.Timedelta(5, "D"),
        price=data.y * 20,
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_sparse_uses_complete_bridge_and_excludes_unreleased_labels(strategy):
    data = _delayed()
    seen = []

    class _Recorder(_Innovation):
        def fit(self, design, labels):
            seen.append(float(labels.max()))
            return super().fit(design, labels)

    settings = {
        "models": {"shop": _recipe(strategy, _Recorder)},
        "windows": 2,
        "known": ("price",),
    }
    sparse = forecast.probabilistic(data, horizon=(1, 3), **settings)
    assert len(sparse) == 8
    assert (sparse["bridge"] == 2).all()
    assert set(sparse["reference"]) == {31, 34}
    assert set(seen) == {31, 34}
    dense = forecast.probabilistic(data, horizon=3, **settings)
    pd.testing.assert_frame_equal(
        sparse, dense[dense["horizon"] != 2].reset_index(drop=True)
    )
    data.loc[35:, "y"] = 1e6
    changed = forecast.probabilistic(data, horizon=[1, 3], **settings)
    pd.testing.assert_series_equal(sparse.prediction, changed.prediction)
    data.loc[38, "known_at"] = data.ds.iloc[37]
    with pytest.raises(ValueError, match="known_at"):
        forecast.probabilistic(data, horizon=[1, 3], **settings)


def test_recursive_filters_training_examples_by_historical_release_times():
    data = _delayed()
    # One publication arrives too late to supply lag 1 and one future
    # feature arrives exactly at the historical cutoff.
    data.loc[6, "available_at"] = data.ds.iloc[9]
    data.loc[17, "known_at"] = data.ds.iloc[19]
    seen = []

    class _Recorder(_Innovation):
        def fit(self, design, labels):
            seen.append(set(labels))
            return super().fit(design, labels)

        def predict(self, design):
            return design[:, 0] + design[:, 1]

    rows = forecast.probabilistic(
        data,
        {"shop": _recipe(factory=_Recorder)},
        horizon=[1, 3],
        windows=1,
        known=("price",),
    )
    assert seen == [set(range(1, 35)) - {7, 17}] * 2
    expected = 34 + data.price.iloc[35:].cumsum()
    np.testing.assert_allclose(
        rows["prediction"], expected.iloc[[2, 4]].repeat(2)
    )


def test_actual_boosted_paths_agree_with_single_step_and_score_across_windows():
    data = _data()

    def trees(level):
        return ensemble.GradientBoostingRegressor(
            loss="quantile", alpha=level, n_estimators=4, random_state=0
        )

    models = {
        name: forecast.quantile_regression(
            _LEVELS, strategy=name, estimator_factory=trees
        )
        for name in ("direct", "recursive", "stacked")
    }
    rows = forecast.probabilistic(data, models, horizon=[1, 3], windows=2)
    first = rows[rows.horizon == 1]
    np.testing.assert_array_equal(
        first[first.model == "direct"].prediction,
        first[first.model == "recursive"].prediction,
    )
    scores = forecast.distribution_scores(rows)
    assert set(scores["model"]) == set(models)
    assert np.isfinite(scores["pinball"]).all()


@pytest.mark.parametrize(
    "options",
    [
        {"quantiles": [0.5]},
        {"paths": 1},
        {"paths": False},
        {"paths": 3.1},
        {"seed": -1},
        {"seed": True},
        {"seed": np.timedelta64(1, "D")},
        {"seed": 3.1},
        {"estimator_factory": lambda q: None},
        {"strategy": "direct", "paths": 2},
        {"strategy": "stacked", "seed": 0},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        forecast.quantile_regression(**{"strategy": "recursive", **options})


@pytest.mark.parametrize("leads", [(1, 1), (), (0, 1), (2, 1), b"1", "1"])
def test_invalid_leads(leads):
    with pytest.raises(ValueError):
        forecast.probabilistic(_data(), {"one": _recipe()}, horizon=leads)


def test_short_history_and_nonfinite_predictions():
    with pytest.raises(ValueError, match="at least"):
        forecast.probabilistic(_data(1), {"one": _recipe()}, horizon=1)

    class _Extreme(_Innovation):
        def predict(self, design):
            return np.full(len(design), np.finfo(float).max)

    model = forecast.quantile_regression(
        estimator_factory=_Extreme, strategy="recursive"
    )
    with pytest.raises(ValueError, match="Rescaled"):
        forecast.probabilistic(_data(), {"one": model}, horizon=1)


def _boosted(level):
    return ensemble.HistGradientBoostingRegressor(
        loss="quantile", quantile=level, max_iter=15, random_state=0
    )


def test_masked_strategy_trains_masked_tabular_at_every_level():
    """Later leads miss the short lags, so each level needs the same mask."""
    wave = 30 + 9 * np.sin(np.arange(60)) + np.arange(60) % 7
    data = pd.concat(
        [_data(60).assign(unique_id=k, y=wave * k) for k in (1, 100)]
    )
    options = {"lags": (1, 7), "seed": 4, "latest": False}
    levels = (0.9, 0.2)
    model = forecast.quantile_regression(
        levels, estimator_factory=_boosted, strategy="masked", **options
    )
    rows = forecast.probabilistic(data, {"m": model}, horizon=9, windows=2)
    single = {
        str(q): forecast.masked_tabular(_boosted(q), **options) for q in levels
    }
    expected = forecast.backtest(data, single, horizon=9, windows=2)
    keys = ["unique_id", "ds"]
    wide = rows.pivot(index=keys, columns="quantile", values="prediction")
    other = expected.pivot(index=keys, columns="model", values="prediction")
    np.testing.assert_array_equal(wide, np.sort(other, axis=1))


def test_masked_strategy_has_trees_that_read_missing_lags():
    """Every lead after the first misses the only lag."""
    model = forecast.quantile_regression(
        (0.1, 0.9), strategy="masked", lags=[1]
    )
    noise = np.random.default_rng(3).normal(size=400)
    data = _data(400).assign(y=50 + noise)
    rows = forecast.probabilistic(data, {"m": model}, horizon=20)
    low, high = (rows[rows["quantile"] == q].prediction for q in (0.1, 0.9))
    np.testing.assert_allclose(low.mean(), 50 - 1.28, atol=0.5)
    np.testing.assert_allclose(high.mean(), 50 + 1.28, atol=0.5)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"strategy": "mask"}, "'stacked', 'masked' or 'recursive'"),
        ({"strategy": "masked", "paths": 9}, "Only recursive forecasts"),
        ({"strategy": "stacked", "seed": 1}, "recursive and masked"),
        ({"strategy": "direct", "paths": 9}, "Only recursive forecasts"),
    ],
)
def test_strategies_refuse_options_that_they_would_ignore(options, match):
    with pytest.raises(ValueError, match=match):
        forecast.quantile_regression(**options)
