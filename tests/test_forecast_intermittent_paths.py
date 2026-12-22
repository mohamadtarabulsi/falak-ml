# SPDX-License-Identifier: SUL-1.0
"""Count paths, whole-window scoring and released-error calibration."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import distribution_scores
from falak_ml.forecast import inventory_scores
from falak_ml.forecast import probabilistic
from falak_ml.forecast.intermittent_paths import _hazards
from falak_ml.forecast.intermittent_paths import intermittent_samples
from falak_ml.forecast.lead_time import lead_time_orders
from falak_ml.forecast.lead_time import lead_time_totals


def _sales(values):
    return pd.DataFrame(
        {
            "unique_id": "part",
            "ds": pd.date_range("2025-01-01", periods=len(values)),
            "y": values,
        }
    )


def _historical(actuals=(5, 8, 11, 4)):
    """Both trajectories total eight, with opposite days of occurrence."""
    data = []
    for index, actual in enumerate(actuals):
        origin = pd.Timestamp("2024-01-01") + pd.Timedelta(days=index * 2)
        for lead in range(2):
            date = origin + pd.Timedelta(days=lead)
            for sample in range(2):
                data.append(
                    {
                        "unique_id": "part",
                        "model": "renewal",
                        "origin": origin,
                        "ds": date,
                        "horizon": lead + 1,
                        "sample": sample,
                        "prediction": 8 if lead == sample else 0,
                        "actual": actual if lead == 1 else 0,
                        "available_at": date,
                        "train_end": origin - pd.Timedelta(days=1),
                        "reference": 3,
                    }
                )
    return pd.DataFrame(data)


def test_right_censored_renewal():
    # Gaps of one and three periods, followed by two periods without a sale.
    events = np.array([0, 1, 4])
    np.testing.assert_allclose(_hazards(events, 7, 0), [1 / 3, 0, 1, 3 / 7])
    expected = [(1 + 3 / 7) / 4, 1 / 7, (1 + 3 / 7) / 2, 3 / 7]
    np.testing.assert_allclose(_hazards(events, 7, 1), expected)
    np.testing.assert_allclose(_hazards(np.array([4]), 5, 0), [0.2])


def test_regular_renewal_and_zero_history():
    sales = _sales([0, 5, 0, 0] * 4)
    panel = pd.concat([sales, sales.assign(unique_id="other", y=0)])
    model = intermittent_samples(num_samples=7, shrinkage=0)
    paths = probabilistic(panel, {"count": model}, horizon=7)
    assert paths.loc[paths.unique_id == "other", "prediction"].eq(0).all()
    part = paths.loc[paths.unique_id == "part"]
    assert part.prediction.eq(np.where(part.horizon % 4 == 2, 5, 0)).all()
    totals = lead_time_totals(paths)
    assert totals.prediction.eq(
        np.where(totals.unique_id == "part", 10, 0)
    ).all()
    assert "actual" not in totals


def test_iid_sizes_and_stream_independence():
    sales = _sales([0, 0, 3, 7] * 3)
    panel = pd.concat([sales.assign(unique_id="first"), sales])
    model = intermittent_samples(num_samples=5000, method="iid", seed=117)
    raw = probabilistic(sales, {"count": model}, horizon=2)
    both = probabilistic(
        panel.sample(frac=1, random_state=2), {"count": model}, horizon=2
    )
    same = both.loc[both.unique_id == "part"].reset_index(drop=True)
    pd.testing.assert_frame_equal(raw, same)
    mass = raw.prediction.value_counts(normalize=True).sort_index()
    assert list(mass.index) == [0, 3, 7]
    np.testing.assert_allclose(mass, [0.5, 0.25, 0.25], atol=0.02)


def test_forecast_simulates_hidden_gap_without_unreleased_sales():
    sales = _sales([1, 0, 0] * 12)
    sales["available_at"] = sales.ds + pd.Timedelta(days=2)
    models = {"renewal": intermittent_samples(num_samples=9, shrinkage=0)}
    raw = probabilistic(sales, models, horizon=3, windows=1)
    assert raw.bridge.eq(2).all()
    assert raw.prediction.eq((raw.horizon == 1).astype(float)).all()
    sales.loc[sales.ds > raw.train_end.iloc[0], "y"] = 999
    other = probabilistic(sales, models, horizon=3, windows=1)
    pd.testing.assert_series_equal(raw.prediction, other.prediction)
    assert other.actual.eq(999).all()


@pytest.mark.parametrize(
    "params",
    [
        {"num_samples": 0},
        {"seed": -1},
        {"seed": True},
        {"method": "wrong"},
        {"shrinkage": False},
        {"shrinkage": np.inf},
        {"shrinkage": -1.0},
    ],
)
def test_invalid_sampling_options(params):
    with pytest.raises(ValueError):
        intermittent_samples(**params)


@pytest.mark.parametrize("value", [-1, 0.5, 2**53])
def test_invalid_units(value):
    data = _sales([0, 1, value] * 4)
    with pytest.raises(ValueError, match="integer"):
        probabilistic(data, {"count": intermittent_samples()}, horizon=1)


def test_known_input_rejected():
    data = _sales([1, 0, 1, 0, 1, 0, 0]).assign(promo=1)
    with pytest.raises(ValueError, match="covariates"):
        intermittent_samples()(
            data.iloc[:-1], data.iloc[-1:].drop(columns="y"), freq="D"
        )


def test_lead_time_preserves_paths_and_scores_whole_window():
    raw = _historical([5]).sample(frac=1, random_state=1)
    totals = lead_time_totals(raw)
    assert list(totals.prediction) == [8, 8]
    assert totals.actual.eq(5).all()
    assert totals.ds.eq(raw.ds.max()).all()
    assert totals.reference.eq(6).all()
    assert totals.horizon.eq(1).all()
    assert totals.lead_time.eq(2).all()
    assert distribution_scores(totals).crps.item() == pytest.approx(3)
    costs = inventory_scores(totals, shortage_cost=4, surplus_cost=2)
    assert costs.cost.item() == pytest.approx(6)
    with pytest.raises(ValueError, match="unaggregated"):
        lead_time_totals(totals)


def test_calibration_uses_latest_release_strictly_before_origin():
    raw = _historical()
    # First window has a late first component. Exclude it at both later
    # origins up to and including its exact release timestamp.
    release = raw.origin.unique()[2]
    raw.loc[raw.ds == raw.ds.min(), "available_at"] = release
    totals = lead_time_totals(raw)
    assert totals.available_at.iloc[0] == release
    orders = lead_time_orders(raw, calibration=raw, level=0.5)
    assert list(orders.n_calibration) == [0, 0, 1, 3]
    assert orders.quantity.isna().tolist() == [True, True, False, False]
    assert orders.covered.isna().tolist() == [True, True, False, False]
    assert list(orders.quantity.iloc[2:]) == [8, 8]
    assert list(orders.covered.iloc[2:]) == [False, True]
    assert list(orders.shortage.iloc[2:]) == [3, 0]
    assert list(orders.surplus.iloc[2:]) == [0, 4]
    limited = lead_time_orders(raw, calibration=raw.copy(), level=0.5, window=1)
    assert limited.correction.iloc[-1] == 3
    assert limited.quantity.iloc[-1] == 11


def test_order_rank_and_missing_calibration():
    raw = _historical()
    actual = raw.iloc[:-4]
    live = raw.iloc[-4:].drop(columns=["actual", "available_at"])
    forecasts = pd.concat(
        [
            live,
            live.assign(unique_id="new"),
            live.assign(model="different"),
        ]
    )
    calibrated = lead_time_orders(forecasts, calibration=actual, level=0.75)
    available = calibrated.dropna(subset=["quantity"])
    assert available.quantity.item() == 11
    assert available.n_calibration.item() == 3
    assert calibrated.n_calibration.eq(0).sum() == 2
    assert "shortage" not in calibrated
    warmup = lead_time_orders(live, calibration=actual, level=0.8)
    assert warmup.quantity.isna().all()
    clipped = lead_time_orders(
        live.assign(prediction=0), calibration=actual.iloc[:4], level=0.5
    )
    assert clipped.quantity.item() == 0


def test_order_ranks_match_sorted_reference():
    rng = np.random.default_rng(171)
    raw = _historical(rng.integers(0, 25, size=31))
    raw["available_at"] += pd.to_timedelta(
        np.repeat(rng.integers(0, 11, size=62), 2), unit="D"
    )
    result = lead_time_orders(raw, calibration=raw, level=0.7, window=8)
    for row in result.itertuples():
        prior = (
            result.loc[result.available_at < row.origin]
            .sort_values(["available_at", "origin"])
            .tail(8)
        )
        errors = sorted(prior.actual - prior.base_quantity)
        rank = int(np.ceil((len(prior) + 1) * 0.7))
        assert row.n_calibration == len(prior)
        if rank > len(prior):
            assert np.isnan(row.quantity)
        else:
            assert row.quantity == max(0, row.base_quantity + errors[rank - 1])


def test_invalid_grids():
    raw = _historical()
    with pytest.raises(ValueError, match="consecutive"):
        lead_time_totals(raw.iloc[:-2])
    with pytest.raises(ValueError, match="consecutive"):
        lead_time_totals(raw.assign(ds=raw.origin))
    with pytest.raises(ValueError, match="reference"):
        lead_time_totals(raw.assign(reference=raw.horizon))
    other = raw.assign(model="iid")
    with pytest.raises(ValueError, match="Inconsistent dates"):
        lead_time_totals(
            pd.concat(
                [
                    raw,
                    other.assign(
                        ds=other.ds + pd.Timedelta(hours=1),
                        available_at=other.available_at + pd.Timedelta(hours=1),
                    ),
                ]
            )
        )
    with pytest.raises(ValueError, match="Conflicting"):
        lead_time_totals(pd.concat([raw, other.assign(actual=12)]))
    with pytest.raises(ValueError, match="integer counts"):
        lead_time_totals(raw.assign(actual=2**52))
    with pytest.raises(ValueError, match="integer counts"):
        lead_time_totals(raw.assign(prediction=0.1))
    with pytest.raises(ValueError, match="train_end"):
        lead_time_totals(raw.assign(train_end=raw.origin))


def test_invalid_calibration():
    raw = _historical()
    live = raw.drop(columns=["actual", "available_at"])
    with pytest.raises(ValueError, match="historical"):
        lead_time_orders(live, calibration=live)
    with pytest.raises(ValueError, match="lead times"):
        lead_time_orders(raw, calibration=raw.loc[raw.horizon == 1])
    with pytest.raises(ValueError, match="level"):
        lead_time_orders(raw, calibration=raw, level=1.0)
    with pytest.raises(ValueError, match="window"):
        lead_time_orders(raw, calibration=raw, window=0)
    with pytest.raises(ValueError, match="exact integer"):
        lead_time_orders(
            live.iloc[-4:].assign(prediction=2**51),
            calibration=raw.iloc[:4].assign(actual=2**51, prediction=0),
            level=0.5,
        )


def test_paths_without_a_point_reference():
    raw = _historical().drop(columns="reference")
    totals = lead_time_totals(raw)
    assert "reference" not in totals
    assert totals.prediction.eq(8).all()
    orders = lead_time_orders(raw, calibration=raw, level=0.5)
    assert orders.quantity.iloc[-1] == 8
