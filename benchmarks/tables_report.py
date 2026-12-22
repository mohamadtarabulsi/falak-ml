# SPDX-License-Identifier: SUL-1.0
"""Turns the results of tables_vs_autogluon.py into plain tables.

Only splits that every listed method ran are compared. A method that failed on
a split gets the loss of guessing the class shares or the mean there.
"""

import argparse
import json
import pathlib
import typing

import numpy as np
import pandas as pd

_CASE = ["table", "repeat"]
_DRAWS = 1000


def read(paths: list[pathlib.Path], seconds: int) -> pd.DataFrame:
    """Reads the rows of one time limit and names each method."""
    lines = [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    rows = pd.DataFrame(lines)
    rows = rows[rows["seconds"] == seconds].copy()
    rows["method"] = rows["tool"] + " " + rows["preset"]
    rows["failed"] = rows["loss"].isna()
    return rows.drop_duplicates(["method", *_CASE], keep="last")


def grid(rows: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Returns losses by split and method, with guesses for failures."""
    rows = rows[rows["method"].isin(methods)]
    guess = rows.groupby(_CASE)["guess"].max()
    ran = rows.pivot(index=_CASE, columns="method", values="failed").notna()
    losses = rows.pivot(index=_CASE, columns="method", values="loss")
    complete = ran.all(axis=1)
    losses = losses.apply(lambda column: column.fillna(guess))
    return losses.loc[complete, methods]


def scores(losses: pd.DataFrame, guess: pd.Series) -> pd.DataFrame:
    """Maps each split to 1 for the best method and 0 for guessing."""
    best = losses.min(axis=1)
    gain = losses.rsub(guess, axis=0).div(guess - best, axis=0)
    return gain.clip(lower=0)


def _beats(losses: np.ndarray) -> np.ndarray:
    """Counts how often each method beats each other one, halving ties."""
    left, right = losses[:, :, None], losses[:, None, :]
    return ((left < right) + 0.5 * (left == right)).sum(axis=0)


def elo(losses: np.ndarray, rounds: int = 200) -> np.ndarray:
    """Fits ratings that average 1000, where 400 points mean 10 to 1 odds.

    These are Bradley-Terry strengths, found by the steps of Hunter (2004).
    Half a draw is added to every pair, so a clean sweep stays finite.
    """
    wins = _beats(losses) + 0.25
    np.fill_diagonal(wins, 0)
    games = wins + wins.T
    strength = np.ones(len(wins))
    for _ in range(rounds):
        shared = games / (strength[:, None] + strength[None, :])
        strength = wins.sum(axis=1) / shared.sum(axis=1)
        strength /= np.exp(np.log(strength).mean())
    return 1000 + 400 * np.log10(strength)


def intervals(losses: np.ndarray, seed: int = 0) -> np.ndarray:
    """Draws tables again and again for the 95% range of each rating."""
    rng = np.random.default_rng(seed)
    count = len(losses)
    found = [
        elo(losses[rng.integers(count, size=count)]) for _ in range(_DRAWS)
    ]
    return np.quantile(found, [0.025, 0.975], axis=0)


def summary(rows: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Builds one line per method."""
    losses = grid(rows, methods)
    kept = rows.set_index(_CASE).loc[losses.index].reset_index()
    guess = kept.groupby(_CASE)["guess"].max()
    tables = losses.groupby("table").mean()
    ratings = elo(tables.to_numpy())
    low, high = intervals(tables.to_numpy())
    by = kept[kept["method"].isin(methods)].groupby("method")
    speed = by["test_rows"].sum() / by["predict_seconds"].sum()
    relative = scores(losses, guess).groupby("table").mean()
    result = {
        "score": relative.mean().round(3),
        "best_on": tables.eq(tables.min(axis=1), axis=0).sum(),
        "elo": pd.Series(ratings, methods).round(),
        "elo_low": pd.Series(low, methods).round(),
        "elo_high": pd.Series(high, methods).round(),
        "seconds": by["fit_seconds"].median(),
        "longest": by["fit_seconds"].max(),
        "rows_per_second": speed.round(),
        "megabytes": (by["bytes"].median() / 1e6).round(1),
        "failed": by["failed"].sum(),
    }
    return pd.DataFrame(result).sort_values("score", ascending=False)


def duels(losses: pd.DataFrame, ours: str, theirs: str) -> pd.DataFrame:
    """Compares two methods table by table, from best to worst for ours."""
    means = losses.groupby("table")[[ours, theirs]].mean()
    change = 100 * (means[ours] / means[theirs] - 1)
    means["difference_percent"] = change.round(1)
    return means.sort_values("difference_percent")


class _Arguments(typing.NamedTuple):
    """Options of the command line."""

    results: list[pathlib.Path]
    seconds: int
    methods: list[str]


def _arguments() -> _Arguments:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=pathlib.Path, nargs="+")
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["falak best", "autogluon best"],
        help="Tool and preset. The first two are compared table by table.",
    )
    return _Arguments(**vars(parser.parse_args()))


def main() -> None:
    """Prints the summary and the duel as Markdown."""
    args = _arguments()
    rows = read(args.results, args.seconds)
    losses = grid(rows, args.methods)
    tables = losses.index.get_level_values("table").nunique()
    print(f"{len(losses)} splits of {tables} tables\n")
    print(summary(rows, args.methods).to_string())
    print()
    print(duels(losses, *args.methods[:2]).to_string())


if __name__ == "__main__":
    main()
