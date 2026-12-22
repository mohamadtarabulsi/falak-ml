# SPDX-License-Identifier: SUL-1.0
"""Figures joined as they were known at each forecast."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _versions(seed: int, ids: str) -> pd.DataFrame:
    """Draws figures that arrive late, out of order and more than once."""
    rng = np.random.default_rng(seed)
    parts = []
    for name in ids:
        periods = np.repeat(np.arange(20), 3)
        table = pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.Timestamp("2023-12-20")
                + pd.to_timedelta(periods, "D"),
                "published_at": pd.Timestamp("2023-12-14")
                + (2 * periods + rng.integers(0, 40, 60))
                * pd.Timedelta(12, "h"),
                "sales": rng.normal(size=60),
                "costs": np.where(rng.random(60) < 0.3, np.nan, rng.random(60)),
            }
        )
        parts.append(table.drop_duplicates(["ds", "published_at"]))
    return pd.concat(parts).sample(frac=1, random_state=seed)


def _lookup(
    versions: pd.DataFrame, decision: pd.Timestamp, name: str
) -> pd.Series:
    """Finds the newest version of every period public before a decision."""
    public = versions[versions["published_at"] < decision].dropna(subset=name)
    return (
        public.sort_values("published_at").groupby("ds")[name].last()
    ).sort_index()


@pytest.mark.parametrize("match", ("latest", "date"))
@pytest.mark.parametrize("horizon", (1, 4))
def test_matches_a_direct_lookup(match: str, horizon: int) -> None:
    """Checks every joined cell against a search of the version table.

    Args:
        match: Which period each row uses.
        horizon: Longest forecast that will use the figures.
    """
    versions = _versions(5, "ab")
    dates = pd.date_range("2023-12-20", periods=45)
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], 45),
            "ds": [*dates, *dates],
            "y": 1.0,
        },
        index=np.arange(90) + 7,
    )
    lags = (0, 2) if match == "latest" else (0,)
    result = forecast.join_published(
        data, versions, horizon=horizon, match=match, lags=lags
    )
    pd.testing.assert_frame_equal(result[["unique_id", "ds", "y"]], data)
    checked = 0
    for name, group in result.groupby("unique_id"):
        own = versions[versions["unique_id"] == name]
        for place, row in enumerate(group.to_dict("records")):
            for column in ("sales", "costs"):
                known = pd.Series(dtype=float)
                if place >= horizon - 1:
                    decision = row["ds"] - pd.Timedelta(horizon - 1, "D")
                    known = _lookup(own, decision, column)
                if match == "date":
                    expected = [known.get(row["ds"], np.nan)]
                else:
                    expected = [
                        known.iloc[-1 - lag] if lag < len(known) else np.nan
                        for lag in lags
                    ]
                names = [column, f"{column}_lag2"][: len(lags)]
                np.testing.assert_equal([row[key] for key in names], expected)
                checked += np.isfinite(expected).sum()
    assert checked > 20
    used = result.dropna(subset="known_at")
    assert (
        used["known_at"] < used["ds"] - pd.Timedelta(horizon - 1, "D")
    ).all()


def test_a_planted_revision_does_not_help() -> None:
    """The final figure holds the answer, but nobody had it in time."""
    rng = np.random.default_rng(2)
    dates = pd.date_range("2024-01-01", periods=160)
    target = rng.normal(size=160)
    first = pd.DataFrame(
        {
            "ds": dates,
            "published_at": dates - pd.Timedelta(1, "D"),
            "signal": rng.normal(size=160),
        }
    )
    final = first.assign(
        published_at=dates + pd.Timedelta(9, "D"), signal=target
    )
    data = pd.DataFrame({"unique_id": "x", "ds": dates, "y": target})
    models = {"ridge": forecast.regression(lags=[1])}

    def error(versions: pd.DataFrame) -> float:
        table = forecast.join_published(data, versions, match="date")
        result = forecast.backtest(
            table.dropna(), models, known=["signal"], horizon=1, windows=40
        )
        return (result["actual"] - result["prediction"]).abs().mean()

    honest = error(pd.concat([first, final]))
    with pytest.warns(forecast.LeakageWarning, match="'signal' almost"):
        leaked = error(final.assign(published_at=first["published_at"]))
    assert honest == error(first)
    assert honest > 0.6 > 0.2 > leaked


def test_shared_figures_and_existing_release_times() -> None:
    """Every series sees a figure without unique_id, and known_at only grows."""
    data = pd.DataFrame(
        {
            "unique_id": ["a", "b"],
            "ds": ["2024-01-05", "2024-01-05"],
            "known_at": ["2024-01-01", "2024-01-04"],
        }
    )
    rates = pd.DataFrame(
        {
            "ds": ["2023-12-31"],
            "published_at": ["2024-01-02T09:00-05:00"],
            "rate": [5],
        }
    )
    result = forecast.join_published(data, rates)
    assert result["rate"].tolist() == [5, 5]
    assert result["known_at"].tolist() == [
        pd.Timestamp("2024-01-02 14:00"),
        pd.Timestamp("2024-01-04"),
    ]


@pytest.mark.parametrize(
    "changes,options,message",
    (
        ({}, {"match": "newest"}, "match"),
        ({}, {"match": "date", "lags": (1,)}, "match"),
        ({}, {"lags": (0, 0)}, "lags"),
        ({}, {"lags": (-1,)}, "lags"),
        ({}, {"horizon": 0}, "horizon"),
        ({"rate": np.inf}, {}, "finite"),
        ({"ds": "2024-01-01"}, {}, "published at once"),
        ({"y": 1}, {}, "already in data"),
        ({"unique_id": "a"}, {}, "unique_id"),
    ),
)
def test_invalid_requests(changes: dict, options: dict, message: str) -> None:
    """Checks that ambiguous versions or settings are named.

    Args:
        changes: Replaced columns of the version table.
        options: Join settings.
        message: Expected part of the error.
    """
    rates = pd.DataFrame(
        {
            "ds": ["2024-01-01", "2024-01-02"],
            "published_at": "2024-01-03",
            "rate": 1.0,
        }
    ).assign(**changes)
    data = pd.DataFrame({"ds": ["2024-01-05"], "y": 1.0})
    with pytest.raises(ValueError, match=message):
        forecast.join_published(data, rates, **options)


def test_rejects_tables_without_versions() -> None:
    """A table needs values and publication times, and data unique rows."""
    rates = pd.DataFrame({"ds": ["2024-01-01"], "rate": 1.0})
    data = pd.DataFrame({"ds": ["2024-01-05"] * 2})
    with pytest.raises(ValueError, match="published_at"):
        forecast.join_published(data, rates)
    with pytest.raises(ValueError, match="one row"):
        forecast.join_published(data, rates.assign(published_at="2024-01-02"))
