# SPDX-License-Identifier: SUL-1.0
"""Keep a permanent count of every model and trading rule that was tried."""

from collections import abc
import contextlib
import contextvars
import datetime
import decimal
import json
import pathlib
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from falak_ml import _fingerprint
from falak_ml.forecast import _trial_settings
from falak_ml.stats import dsr_pbo
from falak_ml.stats import pbo

_ACTIVE: contextvars.ContextVar["TrialLog | None"] = contextvars.ContextVar(
    "falak_trial_log", default=None
)
_START = "0" * 64
_SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    body TEXT NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS keep_values BEFORE UPDATE ON trials
BEGIN SELECT RAISE(ABORT, 'A trial log only accepts new entries'); END;
CREATE TRIGGER IF NOT EXISTS keep_entries BEFORE DELETE ON trials
BEGIN SELECT RAISE(ABORT, 'A trial log only accepts new entries'); END;
"""
_COLUMNS = (
    *("time", "kind", "model", "settings", "data"),
    *("rows", "origins", "mae", "details"),
)


@contextlib.contextmanager
def paused() -> abc.Iterator[None]:
    """Keeps repeated checks of a chosen model out of the open log."""
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _seal(previous, body):
    """Chains each entry to the one before it."""
    return _fingerprint.digest([previous, body])


def _money(values):
    return [decimal.Decimal(repr(float(value))) for value in values]


class TrialLog:
    """An append-only file that counts what you tried on your data.

    Entries stay after Python restarts. Reading the file fails if an entry
    was changed or removed, although someone able to rewrite the whole file
    can still forge it.
    """

    def __init__(self, path: str | pathlib.Path):
        """Opens a log, creating the file if it doesn't exist.

        Args:
            path: SQLite file on a local disk. Its folder must exist.
        """
        self._path = pathlib.Path(path)
        self._tokens: list = []
        with self._open() as connection:
            connection.executescript(_SCHEMA)
        self._read()

    @contextlib.contextmanager
    def _open(self):
        """Commits the block, or rolls it back if an error is raised."""
        connection = sqlite3.connect(self._path, timeout=60)
        with contextlib.closing(connection), connection:
            yield connection

    def __enter__(self) -> "TrialLog":
        """Records every backtest, fit and tuning run inside the block."""
        self._tokens.append(_ACTIVE.set(self))
        return self

    def __exit__(self, *_):
        _ACTIVE.reset(self._tokens.pop())

    def _verified(self, connection):
        """Loads the entries and checks that none was edited or removed."""
        rows = connection.execute(
            "SELECT id, body, sha256 FROM trials ORDER BY id"
        ).fetchall()
        issued = connection.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'trials'"
        ).fetchone()
        previous, entries = _START, []
        for expected, (index, body, sha256) in enumerate(rows, start=1):
            previous = _seal(previous, body)
            if index != expected or previous != sha256:
                raise ValueError(
                    f"Entry {expected} of {self._path} was changed or removed"
                )
            entries.append(json.loads(body))
        if len(rows) != (issued[0] if issued else 0):
            raise ValueError(f"The end of {self._path} was removed")
        return entries, previous

    def _read(self):
        with self._open() as connection:
            return self._verified(connection)[0]

    def _append(self, bodies):
        """Writes entries under a lock so that parallel runs stay in order."""
        with self._open() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _, previous = self._verified(connection)
            for entry in bodies:
                body = _fingerprint.encode(entry).decode()
                previous = _seal(previous, body)
                connection.execute(
                    "INSERT INTO trials (body, sha256) VALUES (?, ?)",
                    (body, previous),
                )

    def add(
        self,
        model: str,
        settings: Any = None,
        *,
        returns: pd.Series | None = None,
    ) -> None:
        """Records something you tried outside the library.

        Args:
            model: Name of the model or trading rule.
            settings: Anything that describes it, such as a dictionary or
                the model itself. The same name and settings count once.
            returns: Optional return per period, indexed by date.
        """
        entry = _entry("manual", model, settings)
        if returns is not None:
            entry["returns"] = _returns(returns)
        self._append([entry])

    def table(self) -> pd.DataFrame:
        """Lists the entries in the order they were recorded."""
        rows = [{key: row.get(key) for key in _COLUMNS} for row in self._read()]
        table = pd.DataFrame(rows, columns=list(_COLUMNS))
        return table.astype({"rows": "Int64", "origins": "Int64"})

    @property
    def count(self) -> int:
        """Counts distinct choices that could have been the final one.

        Every trading rule could have been paired with every model, so
        their counts multiply. Repeating a run on new data adds nothing.
        """
        found: dict[str, set] = {"model": set(), "rule": set(), "manual": set()}
        for row in self._read():
            if row["kind"] in ("rule", "manual"):
                found[row["kind"]].add(row["settings"])
            else:
                found["model"].add(row["settings"])
        models, rules = len(found["model"]), len(found["rule"])
        pairs = models * rules if models and rules else models + rules
        return pairs + len(found["manual"])

    def returns(self) -> pd.DataFrame:
        """Aligns the recorded net returns on the dates they share.

        Each column is one model and trading rule. Repeated positions with
        a different cost keep only the latest version.
        """
        columns = {}
        for index, row in enumerate(self._read(), start=1):
            if "returns" in row:
                dates, values = row["returns"]
                key = row.get("positions", index)
                name = row["model"]
                columns[key] = pd.Series(
                    values, index=pd.to_datetime(dates), name=f"{name} #{index}"
                )
        if not columns:
            raise ValueError("No returns recorded. Call score_after_costs")
        return pd.concat(columns.values(), axis=1, join="inner").sort_index()

    def deflated_sharpe(self, returns: abc.Iterable[float]) -> float:
        """Estimates the chance that returns reflect more than luck.

        Args:
            returns: Returns per period of the strategy you chose.

        Returns:
            Deflated Sharpe probability given everything in this log.
        """
        trials = max(1, self.count)
        return float(dsr_pbo.compute_dsr(_money(returns), n_trials=trials))

    def periods_needed(
        self, returns: abc.Iterable[float], *, confidence: float = 0.95
    ) -> int | None:
        """Estimates the history needed before deflated_sharpe is convincing.

        Args:
            returns: Returns per period of the strategy you chose.
            confidence: Probability that deflated_sharpe has to reach.

        Returns:
            Periods in total at the same Sharpe ratio, or None if the mean
            return isn't positive.
        """
        return dsr_pbo.minimum_track_record(
            _money(returns),
            n_trials=max(1, self.count),
            confidence=decimal.Decimal(repr(float(confidence))),
        )

    def overfitting(self, *, blocks: int = 8) -> float:
        """Estimates how often the best recorded strategy was just lucky.

        Args:
            blocks: Even number of time blocks to split the returns into.

        Returns:
            Share of splits whose best half-sample strategy ranks at or
            below the median on the other half.
        """
        matrix = self.returns()
        trials = [_money(values) for _, values in matrix.items()]
        return float(pbo.compute_pbo_cscv(trials, n_blocks=blocks))


def _entry(kind, model, settings, **fields):
    details = _trial_settings.describe(settings)
    text = json.dumps(details, sort_keys=True)
    # The name separates manual entries that come without settings.
    identity = [str(model), details] if kind == "manual" else details
    return {
        "time": datetime.datetime.now(datetime.UTC).isoformat(),
        "kind": kind,
        "model": str(model),
        "settings": _fingerprint.digest(identity),
        "details": text if len(text) <= 2000 else text[:2000] + "...",
        **fields,
    }


def _returns(series):
    series = pd.Series(series).dropna()
    if series.empty or not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Expected finite returns")
    dates = [str(date) for date in series.index]
    return [dates, [float(value) for value in series]]


def active() -> bool:
    """Returns whether a log is recording."""
    return _ACTIVE.get() is not None


def record(kind, models, data, rows, **options) -> None:
    """Adds one entry per model to the active log, if there is one.

    Args:
        kind: Name of the operation shown in the log.
        models: Mapping of names to forecasting recipes.
        data: History the models were tried on.
        rows: Backtest predictions with model, origin and actual.
        **options: Settings shared by the models, such as the horizon.
    """
    log = _ACTIVE.get()
    if log is None:
        return
    fields = {"data": _trial_settings.frame(data), "rows": len(data)}
    errors = (rows["prediction"] - rows["actual"]).abs()
    scores = errors.groupby(rows["model"], observed=True).mean()
    origins = int(rows["origin"].nunique())
    log._append(  # pylint: disable=protected-access
        _entry(
            kind,
            name,
            [model, options],
            origins=origins,
            mae=float(scores[name]) if np.isfinite(scores[name]) else None,
            **fields,
        )
        for name, model in models.items()
        if name in scores.index
    )


def record_trades(signal, horizon, result) -> None:
    """Adds the trading rule and net returns of score_after_costs."""
    log = _ACTIVE.get()
    if log is None:
        return
    keys = ["unique_id", "ds", "position"]
    log._append(  # pylint: disable=protected-access
        _entry(
            "rule",
            name,
            [signal, horizon],
            positions=_trial_settings.frame(rows[keys].reset_index(drop=True)),
            returns=_returns(result.returns[name]),
        )
        for name, rows in result.trades.groupby("model", observed=True)
    )
