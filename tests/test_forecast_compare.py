# SPDX-License-Identifier: SUL-1.0
"""Verifies paired bootstrap intervals and alignment of rolling forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.compare import compare


def _rows():
    """Creates overlapping forecasts with different errors at every origin."""
    records = []
    dates = pd.date_range("2024-06-01", periods=7)
    for i, origin in enumerate(dates):
        for series in (1, 2):
            for lead in (1, 2, 3):
                day = origin + pd.Timedelta(lead - 1, unit="D")
                actual = series * day.day
                base = 2 * lead - series + i
                gap = (i % 3) * lead + series
                for name, error in (
                    ("base", base),
                    ("accurate", -base / 2),
                    ("variable", gap),
                ):
                    records.append(
                        {
                            "unique_id": series,
                            "origin": origin,
                            "ds": day,
                            "available_at": day + pd.Timedelta(2, unit="D"),
                            "horizon": lead,
                            "actual": actual,
                            "prediction": actual + error,
                            "model": name,
                        }
                    )
    return pd.DataFrame(records)


def test_interval_matches_independent_resampling_of_whole_origins():
    """Reconstructs the interval from dates, including a partial block."""
    data = _rows().sample(frac=1, random_state=15)
    data.index = pd.Index([2] * len(data), name="origin")
    original = data.copy()
    result = compare(
        data,
        reference="base",
        block_size=3,
        seed=192,
        resamples=500,
        confidence=0.8,
    )
    pd.testing.assert_frame_equal(original, data)
    assert result.columns.tolist() == [
        "model",
        "reference",
        "n_origins",
        "mae_gap",
        "lower",
        "upper",
    ]
    assert result.model.tolist() == ["accurate", "variable"]
    assert result.n_origins.tolist() == [7, 7]
    assert result.reference.tolist() == ["base", "base"]

    errors = (data.prediction - data.actual).abs()
    losses = errors.groupby([data.origin, data.model]).mean().unstack()
    starts = np.random.default_rng(192).integers(7, size=(500, 3))
    sampled = (starts[:, :, None] + np.arange(3)) % 7
    indices = sampled.reshape(500, -1)[:, :7]
    for row in result.itertuples():
        delta = (losses[row.model] - losses["base"]).to_numpy()
        assert row.mae_gap == pytest.approx(delta.mean())
        draws = delta[indices].mean(axis=1)
        np.testing.assert_allclose(
            [row.lower, row.upper], np.quantile(draws, [0.1, 0.9])
        )


def test_real_backtest_with_overlap_matches_scoreboard():
    """Checks online selection and ensembles alongside fixed forecasts."""
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=50),
            "y": np.arange(50) ** 2,
        }
    )
    models = {"week": forecast.seasonal(7), "last": forecast.seasonal(1)}
    run = forecast.run(data, models, horizon=4, windows=9, step=1)
    result = compare(run.backtest, reference="week", block_size=4)
    assert set(result.model) == {"auto", "last", "ensemble"}
    mae = run.leaderboard.set_index("model").mae
    for row in result.itertuples():
        assert row.n_origins == 9
        assert row.mae_gap == pytest.approx(mae[row.model] - mae["week"])


def test_common_subset_of_leads_with_tied_forecasts():
    """A single selected lead has one vote per origin and series."""
    rows = _rows().query("horizon == 2").drop(columns="available_at")
    rows["prediction"] = 8
    result = compare(rows, reference="variable", block_size=1)
    assert result.model.tolist() == ["accurate", "base"]
    assert (result[["mae_gap", "lower", "upper"]] == 0).all().all()


def test_exact_pairing_survives_large_shared_losses():
    """Subtracting separately rounded MAEs would erase the smaller gap."""
    rows = _rows().query("horizon == 1").copy()
    rows["actual"] = 0
    rows["prediction"] = np.where(rows.unique_id == 1, 1e308, 0.0)
    rows.loc[(rows.unique_id == 2) & (rows.model == "base"), "prediction"] = 2
    result = compare(rows, reference="base", block_size=2)
    assert (result[["mae_gap", "lower", "upper"]] == -1).all().all()


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        (lambda _: None, "DataFrame"),
        (lambda data: data.drop(columns="actual"), "actual"),
        (lambda data: data.drop(columns="prediction"), "Missing"),
        (lambda data: data.drop(columns="ds"), "Missing"),
        (lambda data: data.head(0), "reference"),
        (lambda data: data.query("model == 'base'"), "candidate"),
        (lambda data: data.assign(model=" "), "model"),
        (lambda data: data.assign(unique_id=None), "Missing"),
        (lambda data: data.assign(origin=None), "Missing"),
        (lambda data: data.assign(ds=data.ds.astype(str)), "datetime"),
        (lambda data: data.assign(horizon=data.horizon - 1), "horizon"),
        (lambda data: data.assign(prediction=np.inf), "finite"),
        (lambda data: data.assign(actual=False), "numeric"),
        (lambda data: data.assign(prediction=np.nan), "Missing"),
        (lambda data: data.assign(prediction="3"), "numeric"),
        (lambda data: data.assign(actual=2**53 + 1), "precision"),
        (
            lambda data: data.assign(actual=-1e308, prediction=1e308),
            "Nonfinite",
        ),
        (lambda data: pd.concat([data, data.iloc[[0]]]), "Duplicate"),
        (lambda data: data.iloc[1:], "complete"),
        (lambda data: data.iloc[3:], "complete"),
        (lambda data: data.assign(horizon=data.horizon + 1), "Horizon 1"),
        (lambda data: data.assign(ds=data.origin), "Horizon 1"),
        (
            lambda data: data.assign(
                horizon=data.horizon.replace({3: 2, 2: 3})
            ),
            "increase",
        ),
    ],
)
def test_invalid_rows(transform, message):
    with pytest.raises(ValueError, match=message):
        compare(transform(_rows()), reference="base", block_size=2)


@pytest.mark.parametrize(
    ("column", "change", "message"),
    [
        ("ds", pd.Timedelta(2, unit="h"), "share target dates"),
        ("available_at", pd.Timedelta(2, unit="h"), "release times"),
        ("actual", 1, "outcomes"),
    ],
)
def test_rejects_different_targets(column, change, message):
    rows = _rows()
    rows.loc[3, column] += change
    with pytest.raises(ValueError, match=message):
        compare(rows, reference="base", block_size=2)


def test_shared_outcome_cannot_change_across_origins():
    rows = _rows()
    rows.loc[rows.horizon == 2, "actual"] += 1
    with pytest.raises(ValueError, match="outcomes"):
        compare(rows, reference="base", block_size=2)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"reference": "missing"}, "reference"),
        ({"reference": ["base"]}, "reference"),
        ({"block_size": 4}, "two blocks"),
        ({"block_size": 0}, "block_size"),
        ({"seed": False}, "seed"),
        ({"confidence": 1}, "confidence"),
        ({"resamples": 99}, "resamples"),
    ],
)
def test_invalid_options(kwargs, message):
    options = {"reference": "base", "block_size": 2, **kwargs}
    with pytest.raises(ValueError, match=message):
        compare(_rows(), **options)
