# SPDX-License-Identifier: SUL-1.0
"""Checks exact allocations, sampled paths and forecast publication cutoffs."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.shapley import Shapley, shapley


def _frame(values):
    return pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=len(values)), "y": values}
    )


def _product(history, future, *, freq):
    assert freq == "D"
    return future.assign(prediction=history.y.tail(2).prod())


def test_exact_shares_the_interaction_and_uses_fixed_target_donors():
    result = shapley(
        _frame([2, 3, 5]),
        {"product": _product},
        horizon=1,
        lag_groups={"latest": [1], "prior": [2]},
    )
    assert isinstance(result, Shapley)
    assert result.method == "exact" and result.evaluations == 4
    row = result.predictions.iloc[0]
    # Both groups use lag 3 as donor. The two intermediate predictions
    # are 5 * 2 and 2 * 3, regardless of which lag we restore first.
    assert row.baseline == 4 and row.prediction == 15
    assert row.attribution_sum == 11 and row.residual == 0
    values = result.contributions.set_index("group").contribution
    assert values.to_dict() == {"latest": 7.5, "prior": 3.5}


def test_exact_three_way_interaction_and_group_order():
    def triple(history, future, *, freq):
        assert freq == "D"
        return future.assign(prediction=history.y.tail(3).prod())

    groups = {"a": [1], "b": [2], "c": [3]}
    for mapping in (groups, dict(reversed(list(groups.items())))):
        result = shapley(
            _frame([0, 2, 3, 5]),
            {"triple": triple},
            horizon=1,
            lag_groups=mapping,
        )
        assert result.evaluations == 8
        assert result.contributions.contribution.eq(10).all()


def test_permutations_match_manual_paths_and_reuse_shared_subsets():
    calls = []

    def model(history, future, *, freq):
        calls.append(tuple(history.y))
        return _product(history, future, freq=freq)

    args = dict(
        data=_frame([2, 3, 5]),
        models={"product": model},
        horizon=1,
        lag_groups={"latest": [1], "prior": [2]},
        method="permutation",
        permutations=9,
        seed=42,
    )
    generator = np.random.default_rng(42)
    paths = [
        [6, 5] if generator.permutation(2)[0] == 0 else [9, 2] for _ in range(9)
    ]
    result = shapley(**args)
    assert result.method == "permutation"
    assert len(set(calls)) == len(calls) == result.evaluations == 4
    np.testing.assert_allclose(
        result.contributions.contribution, np.mean(paths, axis=0)
    )
    same = shapley(**args)
    pd.testing.assert_frame_equal(result.contributions, same.contributions)
    assert result.predictions.residual.item() == pytest.approx(0)


def test_auto_switches_to_permutations_for_seven_groups():
    result = shapley(
        _frame(range(8)),
        {"weekly": forecast.seasonal(7)},
        horizon=7,
        lag_groups={str(i): [i] for i in range(1, 8)},
        permutations=1,
    )
    assert result.method == "permutation" and result.evaluations == 8
    assert result.predictions.prediction.tolist() == list(range(1, 8))
    assert result.predictions.residual.eq(0).all()
    values = result.contributions.pivot(
        index="group", columns="horizon", values="contribution"
    )
    np.testing.assert_array_equal(values, np.diag(np.arange(1, 8))[::-1])


def test_full_forecasts_match_regression_and_seasonal_across_windows():
    data = _frame(np.sin(np.arange(41)) + 4)
    panel = pd.concat([data.assign(unique_id=i, y=data.y + i) for i in (3, 8)])
    panel = panel.iloc[::-1]
    models = {"ridge": forecast.regression(), "week": forecast.seasonal(7)}
    kwargs = dict(data=panel, models=models, horizon=3, max_history=30)
    historical = forecast.backtest(**kwargs, windows=2, step=1, level=None)
    live = forecast.predict(**kwargs)
    result = shapley(
        **kwargs, windows=2, step=1, lag_groups={"recent": [1, 2], "week": [7]}
    )
    keys = ["model", "unique_id", "origin", "ds", "horizon"]
    expected = (
        pd.concat([historical[live.columns], live]).set_index(keys).sort_index()
    )
    predictions = result.predictions.set_index(keys).sort_index()
    pd.testing.assert_series_equal(predictions.prediction, expected.prediction)
    assert predictions.n_train.eq(30).all()
    assert predictions.index.is_unique
    total = result.contributions.groupby(keys).contribution.sum()
    np.testing.assert_allclose(
        total + predictions.baseline, expected.prediction
    )
    np.testing.assert_allclose(predictions.residual, 0, atol=1e-12)


def test_covariates_use_distinct_training_and_future_masks_across_gap():
    data = _frame([1, 2, 3, 4, 5, 6, np.nan])
    data["available_at"] = data.ds + np.timedelta64(1, "D")
    data["known_at"] = data.ds.iloc[0]
    data["offer"] = [10, 20, 30, 40, 50, 60, 70]
    data["price"] = np.arange(7)
    panel = pd.concat(
        [data.assign(unique_id=i, offer=data.offer + i) for i in (0, 100)]
    )
    original = panel.copy()
    calls = []

    def model(history, future, *, freq):
        assert freq == "D" and "y" not in future
        assert future.attrs["forecast_origin"] == data.ds.iloc[-1]
        assert future.price.tolist() == [5, 6, 5, 6]
        assert history.price.tolist() == list(range(5)) * 2
        calls.append((tuple(history.offer), tuple(future.offer)))
        latest = history.groupby("unique_id").offer.last()
        values = future.unique_id.map(latest) + 2 * future.offer
        # A caller-owned forecaster can mutate its own frames.
        history["offer"] = -1
        future["offer"] = -1
        return future.assign(prediction=values).iloc[::-1]

    result = shapley(
        panel,
        {"custom": model},
        horizon=1,
        known=["offer", "price"],
        feature_groups={"past": ["offer"]},
        future_groups={"planned": ["offer"]},
    )
    assert len(set(calls)) == 4
    assert calls[0] == (
        (10, 10, 20, 30, 40, 110, 110, 120, 130, 140),
        (50, 50, 150, 150),
    )
    assert result.predictions.bridge.tolist() == [1, 1]
    assert result.predictions.prediction.tolist() == [190, 490]
    assert result.predictions.baseline.tolist() == [140, 440]
    assert result.contributions.contribution.tolist() == [10, 10, 40, 40]
    pd.testing.assert_frame_equal(panel, original)


def test_late_targets_and_held_out_actuals_cannot_influence_results():
    data = _frame([2, 3, 5, 7, 11, 13])
    data["available_at"] = data.ds + np.timedelta64(1, "D")
    args = dict(
        models={"cycle": forecast.seasonal(2)}, horizon=2, windows=1, live=False
    )
    first = shapley(data, **args)
    data.loc[3:, "y"] = [7000, 11000, 13000]
    second = shapley(data, **args)
    pd.testing.assert_frame_equal(first.predictions, second.predictions)
    pd.testing.assert_frame_equal(first.contributions, second.contributions)
    assert first.predictions.reference.tolist() == [5, 5]
    assert first.predictions.prediction.tolist() == [5, 3]
    assert first.contributions.group.eq("latest").all()
    assert first.contributions.contribution.tolist() == [2, 0]


def test_nested_fits_keep_later_donor_release_times():
    data = _frame([1, 2, 3, np.nan])
    data["cost"] = range(4)
    data["available_at"] = data.ds
    data["known_at"] = data.ds.iloc[0]
    later = data.ds.iloc[2] + np.timedelta64(5, "h")
    data.loc[1, ["available_at", "known_at"]] = later
    times = []

    def model(history, future, *, freq):
        assert freq == "D"
        times.append(
            (
                history.attrs["forecast_releases"][-1],
                history.attrs["forecast_known_at"][-1],
            )
        )
        return future.assign(prediction=0)

    result = shapley(
        data,
        {"nested": model},
        horizon=1,
        known=["cost"],
        lag_groups={"lag": [1]},
        feature_groups={"price": ["cost"]},
    )
    assert times[0] == (later, later)
    assert times[-1] == (data.ds.iloc[2], data.ds.iloc[0])
    assert result.contributions.contribution.eq(0).all()


def test_late_future_covariate_rejected_before_any_refit():
    data = _frame([1, 2, 3, np.nan])
    data["offer"] = range(4)
    data["known_at"] = data.ds
    with pytest.raises(ValueError, match="known_at"):
        shapley(
            data,
            {"never": lambda *args, **kwargs: pytest.fail("Should not fit")},
            horizon=1,
            known=["offer"],
            future_groups={"promo": ["offer"]},
        )


def test_bad_output_from_one_subset_reports_the_model_and_subset():
    def broken(history, future, *, freq):
        assert freq == "D"
        return future.assign(
            prediction=1 if history.y.iloc[-1] == 2 else np.nan
        )

    with pytest.raises(ValueError, match="nonfinite") as caught:
        shapley(_frame([1, 2]), {"broken": broken}, horizon=1)
    assert "'broken'" in caught.value.__notes__[0]
    assert "[] restored" in caught.value.__notes__[0]


def test_extreme_finite_forecasts_cannot_silently_overflow():
    def extreme(history, future, *, freq):
        assert freq == "D"
        return future.assign(prediction=history.y.iloc[-1] * 1e308)

    with pytest.raises(ValueError, match="numeric range"):
        shapley(_frame([-1, 1]), {"extreme": extreme}, horizon=1)


@pytest.mark.parametrize(
    "options,message",
    [
        ({"lag_groups": {}}, "mapping"),
        ({"lag_groups": {" ": [1]}}, "names"),
        ({"lag_groups": {"a": []}}, "sequence"),
        ({"lag_groups": {"a": [1, 1]}}, "overlapping"),
        ({"lag_groups": {"a": [1], "b": [1]}}, "overlapping"),
        ({"lag_groups": {"a": [True]}}, "positive"),
        ({"lag_groups": {"a": [3]}}, "earlier"),
        ({"feature_groups": {"a": ["unknown"]}}, "known"),
        ({"future_groups": {"a": "price"}}, "sequence"),
        (
            {"lag_groups": {"a": [1]}, "future_groups": {"a": ["x"]}},
            "names",
        ),
        ({"live": 1}, "boolean"),
        ({"live": False}, "historical"),
        ({"windows": -1}, "windows"),
        ({"method": "unrecognized"}, "method"),
        ({"permutations": 0}, "permutations"),
        ({"seed": True}, "seed"),
        (
            {
                "method": "exact",
                "lag_groups": {str(i): [i] for i in range(1, 12)},
            },
            "10 groups",
        ),
    ],
)
def test_invalid_groups_and_options(options, message):
    with pytest.raises(ValueError, match=message):
        shapley(
            _frame([1, 2, 3]),
            {"last": forecast.seasonal(1)},
            horizon=1,
            **options,
        )
