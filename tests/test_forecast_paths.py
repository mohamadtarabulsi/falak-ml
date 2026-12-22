# SPDX-License-Identifier: SUL-1.0
"""Checks native forecast path sampling, release timing and dependence."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(*, staggered: bool = False) -> pd.DataFrame:
    """Two correlated series with distinct errors across leads and dates."""
    dates = pd.date_range("2025-01-01", periods=12)
    values = np.arange(len(dates), dtype=float) ** 2
    return pd.DataFrame(
        {
            "ds": dates.append(
                pd.date_range("2025-01-04", periods=12) if staggered else dates
            ),
            "y": np.r_[values, -2 * values],
            "unique_id": np.repeat(["a", "b"], len(dates)),
        }
    )


@pytest.fixture(name="result")
def _result() -> forecast.Run:
    """The final four two-day windows start on January 5, 7, 9 and 11."""
    return forecast.run(
        _series(),
        {"lag": forecast.seasonal(1)},
        horizon=2,
        windows=4,
        level=None,
        ensemble=False,
    )


def test_simulates_entire_error_vectors(result: forecast.Run) -> None:
    """One source origin supplies both leads of both series in each draw."""
    draws = forecast.paths(result, model="auto", num_samples=20, seed=4)
    assert len(draws) == 80
    assert draws["n_origins"].eq(4).all()
    assert draws["model"].eq("auto").all()
    assert draws.groupby("sample")["source_origin"].nunique().eq(1).all()
    assert draws.groupby("sample")["ds"].nunique().eq(2).all()
    assert draws.groupby("sample")["horizon"].nunique().eq(2).all()
    dates = pd.date_range("2025-01-05", periods=4, freq="2D")
    sampled = np.random.default_rng(4).choice(dates, size=20)
    np.testing.assert_array_equal(
        draws.loc[:19, "source_origin"].to_numpy(), sampled
    )
    # The lag model repeats the value on the day before each origin.
    index = pd.DatetimeIndex(sampled).day.to_numpy() - 2
    first = 121 + (index + 1) ** 2 - index**2
    second = 121 + (index + 2) ** 2 - index**2
    expected = np.r_[first, second, -2 * first, -2 * second]
    np.testing.assert_array_equal(draws["prediction"], expected)


def test_quantiles_summarize_the_same_draws(result: forecast.Run) -> None:
    """A fixed seed reproduces the marginal distribution of the raw paths."""
    raw = forecast.paths(result, model="lag", num_samples=12, seed=5)
    levels = [0.95, 0.5, 0.05]
    table = forecast.paths(
        result, model="lag", num_samples=12, seed=5, quantiles=levels
    )
    assert "source_origin" not in table and "sample" not in table
    assert table["quantile"].tolist() == levels * 4
    expected = np.quantile(
        raw["prediction"].to_numpy().reshape(4, 12), levels, axis=1
    )
    np.testing.assert_allclose(table["prediction"], expected.T.ravel())


def test_reproducible_without_mutation(result: forecast.Run) -> None:
    """Sampling is invariant to row and index order and uses a local RNG."""
    past = result.backtest.copy()
    future = result.future.copy()
    expected = forecast.paths(result, model="lag")
    pd.testing.assert_frame_equal(result.future, future)
    pd.testing.assert_frame_equal(result.backtest, past)
    past.loc[past["model"] == "auto", "prediction"] = 1e8
    shuffled = forecast.Run(
        past.sample(frac=1, random_state=0), pd.DataFrame(), future.iloc[::-1]
    )
    pd.testing.assert_frame_equal(
        expected, forecast.paths(shuffled, model="lag")
    )


@pytest.mark.parametrize("release", ["2025-01-13", "2025-02-01"])
def test_excludes_whole_unreleased_vector(
    result: forecast.Run, release: str
) -> None:
    """One delayed release disqualifies the joint draw, even at the cutoff."""
    past = result.backtest
    late = (past["unique_id"] == "b") & (past["ds"] == "2025-01-08")
    past.loc[late, "available_at"] = pd.Timestamp(release)
    draws = forecast.paths(result, model="lag")
    assert draws["n_origins"].eq(3).all()
    assert not draws["source_origin"].eq("2025-01-07").any()
    past.loc[late, "actual"] = np.inf
    pd.testing.assert_frame_equal(draws, forecast.paths(result, model="lag"))
    separate = forecast.paths(result, model="lag", joint=False)
    counts = separate.groupby("unique_id")["n_origins"].first()
    assert counts.to_dict() == {"a": 4, "b": 3}


def test_drops_incomplete_vectors(result: forecast.Run) -> None:
    """Missing historical leads cannot be paired with another origin."""
    past = result.backtest
    remove = (past["unique_id"] == "a") & (past["ds"] == "2025-01-12")
    partial = dataclasses.replace(result, backtest=past[~remove])
    draws = forecast.paths(partial, model="auto")
    assert draws["n_origins"].eq(3).all()
    assert not draws["source_origin"].eq("2025-01-11").any()


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_released_history(
    result: forecast.Run, count: int
) -> None:
    """Unavailable paths cannot silently produce zero-width uncertainty."""
    past = result.backtest
    late = past["origin"] >= pd.Timestamp(2025, 1, 5 + 2 * count)
    past.loc[late, "available_at"] = pd.Timestamp("2025-02-01")
    with pytest.raises(ValueError, match="two complete released"):
        forecast.paths(result, model="auto")


def test_staggered_series_have_independent_cutoffs() -> None:
    """Local series may forecast from different dates and use local errors."""
    result = forecast.run_independent(
        _series(staggered=True),
        {"lag": forecast.seasonal(1)},
        horizon=2,
        windows=4,
    )
    with pytest.raises(ValueError, match="shared future origin"):
        forecast.paths(result, model="lag")
    past = result.backtest
    last = past["ds"] >= "2025-01-12"
    past.loc[last, "available_at"] = pd.Timestamp("2025-01-15")
    draws = forecast.paths(result, model="lag", joint=False)
    assert draws.groupby("unique_id")["n_origins"].first().to_dict() == {
        "a": 3,
        "b": 4,
    }
    assert (
        draws.groupby(["unique_id", "sample"])["source_origin"]
        .nunique()
        .eq(1)
        .all()
    )


@pytest.mark.parametrize("field", ["actual", "available_at"])
def test_overlapping_origins_require_consistent_truth(field: str) -> None:
    """Repeated target dates must share one outcome and release time."""
    result = forecast.run(
        _series(), {"lag": forecast.seasonal(1)}, horizon=2, windows=4, step=1
    )
    assert forecast.paths(result, model="lag")["n_origins"].eq(4).all()
    past = result.backtest
    overlap = past.duplicated(["unique_id", "ds", "model"])
    update = 12345.0 if field == "actual" else pd.Timestamp("2025-01-12")
    past.loc[overlap, field] = update
    with pytest.raises(ValueError, match="Conflicting"):
        forecast.paths(result, model="lag")


@pytest.mark.parametrize(
    "options",
    [
        {"model": "missing"},
        {"model": None},
        {"num_samples": 1},
        {"num_samples": 2.5},
        {"num_samples": True},
        {"seed": True},
        {"seed": -1},
        {"seed": 1.0},
        {"quantiles": []},
        {"quantiles": 0.5},
        {"quantiles": [0.5, 0.5]},
        {"quantiles": [np.nan]},
        {"quantiles": [0.0]},
        {"quantiles": [1.0]},
        {"quantiles": ["0.2"]},
        {"quantiles": np.array([[0.4]])},
    ],
)
def test_rejects_invalid_options(result: forecast.Run, options: dict) -> None:
    """Reject ambiguous labels, seeds, counts or forecast names."""
    with pytest.raises(ValueError):
        forecast.paths(result, **{"model": "auto", **options})


def test_rejects_ambiguous_types(result: forecast.Run) -> None:
    """Only an explicit boolean selects separate sampling."""
    with pytest.raises(TypeError, match="boolean"):
        forecast.paths(result, model="lag", joint=1)
    with pytest.raises(TypeError, match="Run"):
        forecast.paths(result.future, model="lag")


def test_rejects_unaligned_leads(result: forecast.Run) -> None:
    """Same numeric leads must denote the same dates for joint paths."""
    future = result.future
    mask = (future["unique_id"] == "b") & (future["horizon"] == 2)
    future.loc[mask, "ds"] = pd.Timestamp("2025-01-15")
    with pytest.raises(ValueError, match="aligned future"):
        forecast.paths(result, model="auto")
    future.loc[mask, "horizon"] = 3
    with pytest.raises(ValueError, match="consecutive"):
        forecast.paths(result, model="auto")


def test_rejects_overflow_and_nonfinite_inputs(result: forecast.Run) -> None:
    """Reject invalid numeric paths instead of returning infinities."""
    result.backtest["actual"] = 1e308
    result.future["prediction"] = 1e308
    with pytest.raises(ValueError, match="float64 range"):
        forecast.paths(result, model="lag")
    result.future["prediction"] = -np.inf
    with pytest.raises(ValueError, match="finite"):
        forecast.paths(result, model="lag")
