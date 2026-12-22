# SPDX-License-Identifier: SUL-1.0
"""Independent rollout and leakage checks for neural attributions."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.neural_shap import neural_shap_values

pytest.importorskip("torch")


def _history(length=6):
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=length),
            "y": 2 * np.arange(length) + 1.0,
        }
    )


def test_exact_against_independent_interventions():
    """Both lag orderings include their downstream effects on later leads."""
    data = _history()
    fitted = forecast.neural(
        "gru", context=2, block_size=1, calendar=False, epochs=1
    ).fit(data)
    result = neural_shap_values(fitted, data, horizon=3)
    assert result.method.eq("exact").all()
    assert result.n_background.eq(4).all()
    assert result.evaluations.eq(13).all()

    def evaluate(older, newer):
        rows = data.tail(2).assign(y=[older, newer])
        return fitted.predict(rows, horizon=3).prediction.to_numpy()

    full = evaluate(9, 11)
    baseline, first, second = [], [], []
    for older, newer in ((1, 3), (3, 5), (5, 7), (7, 9)):
        base = evaluate(older, newer)
        lag_one = evaluate(older, 11)
        lag_two = evaluate(9, newer)
        baseline.append(base)
        first.append((lag_one - base + full - lag_two) / 2)
        second.append((lag_two - base + full - lag_one) / 2)

    for name, expected in (("lag_1", first), ("lag_2", second)):
        block = result[result.feature == name]
        assert block.role.eq("target").all()
        np.testing.assert_allclose(block.prediction, full, atol=1e-5)
        np.testing.assert_allclose(
            block.base_value, np.mean(baseline, axis=0), atol=1e-5
        )
        np.testing.assert_allclose(
            block.background_std, np.std(baseline, axis=0), atol=1e-5
        )
        np.testing.assert_allclose(
            block.contribution, np.mean(expected, axis=0), atol=1e-5
        )


def _panel():
    dates = pd.date_range("2024-01-01", periods=12)
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 12 + ["b"] * 9,
            "ds": [*dates, *dates[1:-2]],
            "y": np.arange(1, 22),
            "kind": ["school"] * 12 + ["office"] * 9,
            "size": [300] * 12 + [50] * 9,
            "returns": np.arange(21) - 8,
            "promo": np.arange(21) % 3,
            "known_at": "2023-12-30",
        }
    )


def _fit_panel(data):
    return forecast.neural("gru", context=4, block_size=2, epochs=1).fit(
        data,
        known=["promo"],
        past=["returns"],
        static=["size"],
        categorical=["kind"],
    )


def test_mixed_roles_and_unequal_ends(tmp_path):
    """Pooled windows respect ID boundaries and each series' own bridge."""
    data = _panel()
    fitted = _fit_panel(data)
    future = fitted.future_frame(data, horizon=3).assign(
        promo=1, known_at="2024-01-12"
    )
    path = tmp_path / "network.npz"
    fitted.save(path)
    loaded = forecast.load_neural(path)
    options = {
        "horizon": 3,
        "future": future,
        "background": "pooled",
        "max_background": 10,
        "lag_block": 2,
        "permutations": 8,
        "seed": 13,
    }
    result = neural_shap_values(fitted, data, **options)
    pd.testing.assert_frame_equal(
        result, neural_shap_values(loaded, data.iloc[::-1], **options)
    )
    assert result.method.eq("permutation").all()
    assert set(zip(result.role, result.feature)) == {
        ("target", "lag_1_2"),
        ("target", "lag_3_4"),
        ("known_history", "promo"),
        ("known_future", "promo"),
        ("past", "returns"),
        ("static", "size"),
        ("static", "kind"),
    }
    assert result.origin.eq(pd.Timestamp("2024-01-13")).all()
    assert result.groupby("unique_id").bridge.first().to_dict() == {
        "a": 0,
        "b": 2,
    }
    assert result.groupby("unique_id").n_background.first().to_dict() == {
        "a": 9,
        "b": 5,
    }
    keys = ["unique_id", "ds"]
    expected = fitted.predict(data, horizon=3, future=future).set_index(keys)
    rows = result.groupby(keys)
    assert (rows.size() == 7).all()
    pd.testing.assert_series_equal(rows.prediction.first(), expected.prediction)
    np.testing.assert_allclose(
        rows.base_value.first() + rows.contribution.sum(), expected.prediction
    )
    assert result.additivity_error.abs().max() < 1e-10


def test_a_plan_through_the_block_shares_the_explanation():
    """Contributions add up when later days of the plan count as well."""
    data = _panel()
    recipe = forecast.neural(
        "tsmixer", conditional=True, context=4, block_size=3, epochs=1
    )
    fitted = recipe.fit(data, known=["promo"], static=["size"])
    plan = fitted.future_frame(data, horizon=3).assign(
        promo=1, known_at="2024-01-12"
    )
    options = {"max_background": 3, "permutations": 2, "background": "pooled"}
    result = neural_shap_values(fitted, data, horizon=1, future=plan, **options)
    rows = result.groupby("unique_id")
    expected = fitted.predict(data, horizon=1, future=plan)
    np.testing.assert_allclose(rows.prediction.first(), expected.prediction)
    np.testing.assert_allclose(
        rows.base_value.first() + rows.contribution.sum(), expected.prediction
    )


def test_shifted_schedule_matches_manual_baseline():
    """Known values include forecast dates and exclude skipped dates."""
    data = _history(5).assign(promo=[2, 1, 3, 1, 0], known_at="2023-12-01")
    fitted = forecast.neural(
        "gru", context=2, block_size=2, epochs=1, output_chunk_shift=1
    ).fit(data, known=["promo"])
    future = fitted.future_frame(data, horizon=2).assign(
        promo=3, known_at="2024-01-05"
    )
    result = neural_shap_values(fitted, data, horizon=2, future=future)
    assert result.origin.eq(pd.Timestamp("2024-01-06")).all()
    values = result.groupby("ds").first()
    assert values.horizon.to_list() == [2, 3]
    assert values.n_background.eq(1).all()
    assert values.background_std.eq(0).all()
    revised = data.tail(2).assign(y=[1, 3], promo=[2, 1])
    expected = fitted.predict(
        revised, horizon=2, future=future.assign(promo=[1, 0])
    )
    np.testing.assert_allclose(
        values.base_value, expected.prediction, atol=1e-5
    )
    assert values.index.equals(pd.DatetimeIndex(expected.ds))


def test_series_reference_preserves_calendar_and_static_values():
    """A seeded subset of windows can be reconstructed independently."""
    data = _panel()
    fitted = _fit_panel(data)
    data = data[data.unique_id == "a"]
    future = fitted.future_frame(data, horizon=1).assign(
        promo=2, known_at="2024-01-12"
    )
    result = neural_shap_values(
        fitted,
        data,
        horizon=1,
        future=future,
        max_background=2,
        lag_block=4,
        seed=11,
    )
    assert "static" not in result.role.to_list()
    assert result.n_background.eq(2).all()
    expected = []
    for start in np.random.default_rng(11).choice(8, size=2, replace=False):
        context = data.iloc[start : start + 4].assign(
            ds=data.tail(4).ds.to_list()
        )
        scenario = future.assign(promo=data.promo.iloc[start + 4])
        expected.append(
            fitted.predict(context, horizon=1, future=scenario).prediction.iat[
                0
            ]
        )
    np.testing.assert_allclose(result.base_value, np.mean(expected), atol=1e-5)


def test_guards_on_background_and_foreground():
    """A delayed release outside the final context cannot enter the baseline."""
    data = _panel()
    fitted = _fit_panel(data)
    future = fitted.future_frame(data, horizon=3).assign(
        promo=1, known_at="2024-01-12"
    )
    with pytest.raises(ValueError, match="known_at"):
        neural_shap_values(
            fitted, data, horizon=3, future=future.assign(known_at="2024-01-13")
        )
    late = data.assign(available_at=data.ds)
    late.loc[0, "available_at"] = pd.Timestamp("2024-01-13")
    with pytest.raises(ValueError, match="available_at"):
        neural_shap_values(fitted, late, horizon=3, future=future)
    with pytest.raises(ValueError, match="unknown category"):
        neural_shap_values(
            fitted, data.assign(kind="new"), horizon=3, future=future
        )
    with pytest.raises(ValueError, match="training cutoff"):
        neural_shap_values(
            fitted, data[data.ds < "2024-01-12"], horizon=3, future=future
        )
    with pytest.raises(ValueError, match="No background windows"):
        neural_shap_values(
            fitted, data.groupby("unique_id").tail(4), horizon=3, future=future
        )


def test_invalid_options():
    """Rejects unsupported models and ill-defined attribution settings."""
    data = _history()
    with pytest.raises(TypeError, match="FittedNeural"):
        neural_shap_values(None, data, horizon=1)
    fitted = forecast.neural("gru", context=2, block_size=1, epochs=1).fit(data)
    for key, value in (
        ("background", "mix"),
        ("lag_block", False),
        ("max_background", 0),
        ("method", "other"),
        ("permutations", -1),
        ("seed", -3),
    ):
        with pytest.raises(ValueError, match=key):
            neural_shap_values(fitted, data, horizon=1, **{key: value})


def test_pooled_groups_against_separate_rollouts():
    """Every sampled increment matches a direct edit to the raw input."""
    data = _panel()
    data = data[data.ds <= "2024-01-10"].groupby("unique_id").tail(6)
    fitted = _fit_panel(data)
    data = data[(data.unique_id == "b") | (data.ds >= "2024-01-07")]
    future = fitted.future_frame(data, horizon=2).assign(
        promo=4, known_at="2024-01-09"
    )
    report = neural_shap_values(
        fitted,
        data,
        horizon=2,
        future=future,
        background="pooled",
        lag_block=2,
        permutations=1,
        seed=7,
    )
    rows = report[report.unique_id == "a"]
    assert rows.n_background.eq(1).all()
    assert rows.evaluations.eq(8).all()
    observed = data[data.unique_id == "a"].reset_index(drop=True)
    reference = data[data.unique_id == "b"]
    scenario = (
        reference.head(4)
        .assign(ds=observed.ds.to_list(), unique_id="a")
        .reset_index(drop=True)
    )
    planned = future[future.unique_id == "a"].assign(
        promo=reference.promo.tail(2).to_list()
    )

    def predict():
        return fitted.predict(
            scenario, horizon=2, future=planned
        ).prediction.to_numpy()

    before = predict()
    np.testing.assert_allclose(
        rows.groupby("ds").base_value.first(), before, atol=1e-5
    )
    replacements = [
        ("target", "lag_1_2", "y", [2, 3]),
        ("target", "lag_3_4", "y", [0, 1]),
        ("known_history", "promo", "promo", slice(None)),
        ("known_future", "promo", "promo", slice(None)),
        ("past", "returns", "returns", slice(None)),
        ("static", "size", "size", slice(None)),
        ("static", "kind", "kind", slice(None)),
    ]
    for index in np.random.default_rng(7).permutation(7):
        role, name, column, dates = replacements[index]
        if role == "known_future":
            planned[column] = 4
        else:
            scenario.loc[dates, column] = observed.loc[dates, column]
        after = predict()
        block = rows[(rows.role == role) & (rows.feature == name)]
        np.testing.assert_allclose(
            block.contribution, after - before, atol=1e-5
        )
        before = after


def test_multiple_batches_recover_point_forecasts():
    """Attributions remain additive when coalitions span several batches."""
    data = _history(15)
    fitted = forecast.neural(
        "gru", context=6, block_size=1, epochs=1, likelihood="gaussian"
    ).fit(data)
    rows = neural_shap_values(fitted, data, horizon=2)
    assert rows.evaluations.eq(1 + 63 * 8).all()
    assert rows.additivity_error.abs().max() < 1e-10
    np.testing.assert_allclose(
        rows.groupby("ds").prediction.first(),
        fitted.predict(data, horizon=2).prediction,
    )
