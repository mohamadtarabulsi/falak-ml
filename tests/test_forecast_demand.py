# SPDX-License-Identifier: SUL-1.0
"""Checks adaptive demand selection against independent calendar arithmetic."""

import statistics

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import demand


def _frames(
    counts: dict[str, list[int]], horizon: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds matching observed and unreleased panels in reverse date order."""
    size = len(next(iter(counts.values())))
    dates = pd.date_range("2024-01-24", periods=size + horizon)
    index = pd.MultiIndex.from_product(
        [list(counts), dates], names=["unique_id", "ds"]
    )
    frame = index.to_frame(index=False)
    past = frame["ds"] < dates[size]
    history = frame[past].assign(y=np.concatenate(list(counts.values())))
    return history.iloc[::-1], frame[~past].iloc[::-1]


def _options(values: list[int], stop: int, lead: int) -> list[float]:
    """Finds comparable weekdays by looking back from the target date."""
    target = stop + lead - 1
    matching = [i for i in range(stop) if (target - i) % 7 == 0]
    return [
        statistics.median(values[stop - 14 : stop]),
        statistics.mean(values[stop - 28 : stop]),
        statistics.mean(values[i] for i in matching[-4:]),
    ]


def _reference(values: list[int], lead: int, lookback: int) -> float:
    """Replays historical forecasts, checking only resolved outcomes."""
    losses = [0.0, 0.0, 0.0]
    first = max(len(values) - lookback, 27 + lead)
    for target in range(first, len(values)):
        forecasts = _options(values, target - lead + 1, lead)
        for index, forecast in enumerate(forecasts):
            losses[index] += abs(forecast - values[target])
    winner = losses.index(min(losses))
    return _options(values, len(values), lead)[winner]


@pytest.mark.parametrize("lookback", [1, 13, 84, 200])
def test_selection_matches_historical_replay(lookback: int) -> None:
    """Checks the training cutoff at each lead, including a partial week."""
    counts = {
        "shop": np.random.default_rng(19).integers(200, size=161).tolist(),
        "office": [5, 6, 7, 8, 9, 0, 0] * 23,
        "closed": [0] * 161,
    }
    history, future = _frames(counts, 10)
    before = history.copy()
    predict = demand.demand_model(lookback=lookback)
    output = predict(history, future, freq="D")
    pd.testing.assert_frame_equal(history, before)
    pd.testing.assert_frame_equal(
        output[["unique_id", "ds"]], future.reset_index(drop=True)
    )
    expected = [
        _reference(
            counts[row.unique_id], (row.ds - history["ds"].max()).days, lookback
        )
        for row in output.itertuples()
    ]
    np.testing.assert_allclose(output["prediction"], expected)


def test_tie_prefers_recent_median() -> None:
    """A single all-zero window ties all three methods on the last count."""
    history, future = _frames({"first": [0] * 28 + [100]}, 1)
    output = demand.demand_model()(history, future, freq="D")
    assert output["prediction"].tolist() == [0.0]


@pytest.mark.parametrize("lookback", [0, -1, False, 4.1])
def test_invalid_lookback(lookback: object) -> None:
    with pytest.raises(ValueError, match="lookback"):
        demand.demand_model(lookback=lookback)


def test_requires_resolved_errors_at_every_lead() -> None:
    history, future = _frames({"a": [1] * 29}, 2)
    with pytest.raises(ValueError, match="30 observations"):
        demand.demand_model()(history, future, freq="D")


def test_requires_nonnegative_daily_observations() -> None:
    history, future = _frames({"a": [-1] * 30}, 2)
    predict = demand.demand_model()
    with pytest.raises(ValueError, match="daily"):
        predict(history, future, freq="h")
    with pytest.raises(ValueError, match="nonnegative"):
        predict(history, future, freq="D")


def test_recent_errors_skip_unreleased_prefixes_by_series_and_lead():
    rng = np.random.default_rng(290)
    counts = {key: rng.integers(200, size=48).tolist() for key in ("a", "b")}
    history, future = _frames(counts, 4)
    dates = history.ds.sort_values().unique()
    releases = history.ds.copy()
    delayed = (history.unique_id == "a") & (history.ds == dates[41])
    releases.loc[delayed] = dates[47]
    history.attrs["forecast_releases"] = tuple(releases)

    output = demand.demand_model(lookback=3)(history, future, freq="D")
    for row in output.itertuples():
        values = counts[row.unique_id]
        lead = (row.ds - dates[-1]).days
        losses = np.zeros(3)
        used = 0
        for target in reversed(range(27 + lead, len(values))):
            stop = target - lead + 1
            if row.unique_id == "a" and 41 < stop <= 47:
                continue
            candidates = _options(values, stop, lead)
            losses += np.abs(np.array(candidates) - values[target])
            used += 1
            if used == 3:
                break
        expected = _options(values, len(values), lead)[losses.argmin()]
        assert row.prediction == pytest.approx(expected)


def test_reporting_delay_creates_usable_origins_but_late_rows_do_not():
    counts = {"a": list(range(33)), "b": list(range(33, 66))}
    history, future = _frames(counts, 2)
    releases = history.ds + pd.Timedelta(1, "D")
    history.attrs["forecast_releases"] = tuple(releases)
    future.attrs["forecast_origin"] = future.ds.max()
    model = demand.demand_model()
    result = model(history, future, freq="D")
    pd.testing.assert_frame_equal(result, model(*_frames(counts, 2), freq="D"))

    releases.loc[history.unique_id == "a"] = releases.max()
    history.attrs["forecast_releases"] = tuple(releases)
    with pytest.raises(ValueError, match="released.*lead 1"):
        model(history, future, freq="D")
