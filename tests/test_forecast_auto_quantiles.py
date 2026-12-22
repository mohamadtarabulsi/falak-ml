# SPDX-License-Identifier: SUL-1.0
"""Rolling selection among quantile and path forecasts."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml.forecast.auto_quantiles import auto_quantiles
from falak_ml.forecast import forest_distribution


def _data(length=16, delay=0):
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=length),
            "y": 2.0,
            "available_at": pd.date_range(
                pd.Timestamp("2024-01-01") + pd.Timedelta(delay, "D"),
                periods=length,
            ),
        }
    )


def _constant(value, *, paths=False):
    def predict(history, future, *, freq):
        del history, freq
        tag, labels = (
            ("sample", (0, 1)) if paths else ("quantile", (0.1, 0.5, 0.9))
        )
        grid = future[["unique_id", "ds"]]
        return pd.concat(
            [
                grid.assign(prediction=float(value), **{tag: label})
                for label in labels
            ],
            ignore_index=True,
        )

    return predict


def _blend(data):
    return auto_quantiles(
        data,
        {"left": _constant(1), "right": _constant(4, paths=True)},
        horizon=[1, 3],
        windows=4,
        step=1,
        min_samples=1,
    )


def test_release_boundary_and_overlap():
    """Neither fitting nor ranking uses a target released at issue time."""
    data = _data(delay=1)
    result = _blend(data)
    assert result.selected_model == "quantile_ensemble"
    assert result.leaderboard["n"].tolist() == [7] * 3
    assert set(result.future.horizon) == {1, 3}
    assert result.future.shape[0] == 6
    np.testing.assert_allclose(result.future.prediction, 2)
    blends = result.validation.query("model == 'quantile_ensemble'")
    assert blends.available_at.max() < result.future.origin.min()
    assert blends.prediction.iloc[0] == 2.5
    for fit in result.fits.itertuples():
        earlier = blends.loc[
            (blends.available_at < fit.origin) & (blends.horizon == fit.horizon)
        ]
        assert fit.n_released == len(earlier) // 3
        assert fit.cold_start == (fit.n_released == 0)
    data.loc[data.index[-1], "y"] = 1000.0
    revised = _blend(data)
    for key in ("validation", "leaderboard", "future", "fits"):
        pd.testing.assert_frame_equal(
            getattr(result, key), getattr(revised, key)
        )
    pd.testing.assert_frame_equal(result.future, result.predict_quantiles(data))
    np.testing.assert_allclose(
        result.predict_quantiles(_data(17, delay=1)).prediction, 2
    )


def test_macro_and_tie_order():
    """The small series gets equal influence under normalized ranking."""
    data = pd.concat(
        [
            _data().assign(y=value, unique_id=str(value))
            for value in (1.0, 100.0)
        ],
        ignore_index=True,
    )
    models = {"large": _constant(100, paths=True), "small": _constant(1)}
    options = dict(horizon=1, windows=1, ensemble=False, quantiles=(0.5,))
    pooled = auto_quantiles(data, models, **options)
    assert pooled.selected_model == "large"
    assert pooled.fits.empty
    assert set(pooled.future["quantile"]) == {0.5}
    assert pooled.leaderboard.pinball.tolist() == [24.75, 24.75]
    equal = auto_quantiles(data, models, average="macro", **options)
    assert equal.selected_model == "small"
    pd.testing.assert_frame_equal(equal.future, equal.predict_quantiles(data))


def test_lead_weights_and_cutoff():
    data = _data()
    data.loc[data.index[-1], "y"] = 3.0
    result = auto_quantiles(
        data,
        {"early": _constant(2), "late": _constant(3)},
        horizon=(1, 3),
        windows=1,
        horizon_weight=(0, 0, 1),
    )
    assert result.selected_model == "late"
    assert result.leaderboard["n"].tolist() == [1] * 3
    with pytest.raises(ValueError, match="cutoff"):
        result.predict_quantiles(data.iloc[:-1])


def test_native_forests_with_future_inputs():
    data = _data(63).drop(columns=["available_at"])
    data["y"] = np.r_[np.arange(60.0), np.full(3, np.nan)]
    data["promo"] = np.arange(63) % 3
    data["known_at"] = pd.Timestamp("2023-12-01")
    options = dict(
        estimator=ensemble.ExtraTreesRegressor(n_estimators=3, random_state=1),
        windows=(),
        lags=(1, 2),
    )
    result = auto_quantiles(
        data,
        {
            "direct": forest_distribution.forest_quantiles(**options),
            "simulated": forest_distribution.forest_samples(
                samples=8, **options
            ),
        },
        horizon=(1, 3),
        windows=2,
        by=(),
        known=("promo",),
    )
    assert set(result.leaderboard.model) == {
        "direct",
        "simulated",
        "quantile_ensemble",
    }
    assert set(result.future.ds) == set(data.ds.iloc[[60, 62]])
    pd.testing.assert_frame_equal(result.predict_quantiles(data), result.future)


def test_default_tabular_candidates():
    result = auto_quantiles(
        _data(80).assign(y=np.arange(80.0)),
        horizon=1,
        windows=1,
        quantiles=(0.5,),
    )
    assert set(result.leaderboard.model) == {
        "direct",
        "masked",
        "stacked",
        "quantile_ensemble",
    }
    assert result.future.prediction.notna().all()


def test_unstable_distributions():
    def changed(history, future, *, freq):
        return _constant(2, paths=len(history) == 16)(
            history, future, freq=freq
        )

    with pytest.raises(ValueError, match="labels changed"):
        auto_quantiles(_data(), {"test": changed}, horizon=1, windows=1)
    with pytest.raises(ValueError, match="Missing requested quantiles"):
        auto_quantiles(
            _data(),
            {"test": _constant(1)},
            horizon=1,
            windows=1,
            quantiles=[0.01],
        )
    with pytest.raises(ValueError, match="No validation outcomes"):
        auto_quantiles(
            _data(delay=1), {"test": _constant(1)}, horizon=1, windows=1
        )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"models": {"blend": _constant(1)}}, "Reserved"),
        ({"quantiles": None}, "Specify quantiles"),
        ({"average": "median"}, "average"),
        ({"by": ("ds",)}, "Group by"),
        ({"ensemble": 1}, "ensemble"),
        ({"horizon": "1"}, "step count"),
        ({"windows": None}, "windows"),
    ],
)
def test_invalid_options(options, message):
    settings = dict(horizon=1, windows=1)
    settings.update(options)
    with pytest.raises(ValueError, match=message):
        auto_quantiles(_data(), **settings)


@pytest.mark.parametrize("weights", [(0, 1), (1, 4), (4, 1)])
def test_blend_lead_preference(weights):
    """The winning pooled blend must learn the requested lead preference."""
    data = _data().assign(y=np.tile([0.0, 10.0], 8))
    result = auto_quantiles(
        data,
        {"zero": _constant(0), "ten": _constant(10)},
        horizon=2,
        windows=4,
        step=2,
        by=(),
        min_samples=1,
        horizon_weight=weights,
    )
    fits = result.fits.query("model == 'ten'")
    assert fits.n_released.tolist() == [
        step * np.count_nonzero(weights) for step in range(5)
    ]
    assert fits.weight.iloc[0] == 0.5
    np.testing.assert_allclose(
        fits.weight.iloc[1:], int(weights[1] > weights[0])
    )


def test_macro_blend_scales_series_at_each_origin():
    """Large series dominate pooled loss but not the normalized objective."""
    data = pd.concat(
        [
            _data().assign(y=value, unique_id=str(index))
            for index, value in enumerate([1, 100, 100])
        ],
        ignore_index=True,
    )
    models = {"small": _constant(1), "large": _constant(100)}
    options = dict(horizon=1, windows=3, min_samples=1)
    micro = auto_quantiles(data, models, **options)
    macro = auto_quantiles(data, models, average="macro", **options)
    for run, name in [(micro, "large"), (macro, "small")]:
        weights = run.fits.loc[run.fits.model == name, "weight"]
        np.testing.assert_allclose(weights, [0.5, 1, 1, 1])


def test_macro_blend_uses_only_released_volume():
    """Zero volume stays cold until a positive observation is released."""
    data = _data(delay=1).assign(y=0.0)
    data.loc[data.index[-2], "y"] = 7.0
    models = {"zero": _constant(0), "ten": _constant(10)}
    options = dict(horizon=1, windows=5, min_samples=1, average="macro")
    result = auto_quantiles(data, models, **options)
    fits = result.fits.query("model == 'ten'")
    assert fits.n_released.tolist() == [0, 0, 0, 0, 0, 4]
    np.testing.assert_allclose(fits.weight, [0.5] * 5 + [0.0])
    data.loc[data.index[-1], "y"] = 1e6
    revised = auto_quantiles(data, models, **options)
    pd.testing.assert_frame_equal(result.fits, revised.fits)
