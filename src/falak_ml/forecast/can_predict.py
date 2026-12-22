# SPDX-License-Identifier: SUL-1.0
"""Judge within seconds whether a series can be forecast at all."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_horizon
from falak_ml.forecast import _auto_read
from falak_ml.forecast import _early_tests as tests
from falak_ml.forecast import _early_times
from falak_ml.forecast import _early_words as words
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast.cleaning import CleanData
from falak_ml.forecast.data import DataSource

# A gain has to pass this share before it is worth the word yes.
_WORTH = 0.05
# Later forecasts missed the estimate by less than this in 6 of 10 public
# datasets, however steady the tests were.
_LEAST_WIDTH = 0.1
# Seasons of calendars whose cycle is the year.
_YEARLY = (4, 12)


@dataclasses.dataclass(frozen=True, eq=False)
class Predictability:
    """What a forecast can reach, judged before training.

    Print it to read the answer.

    Attributes:
        verdict: yes, maybe, hard to beat, noise, too short or constant.
        gain: Share of the error that a forecast should save against repeating
            an old value, or NaN if nothing could be tested.
        low: Lower end of the likely range of gain.
        high: Upper end of the likely range of gain.
        table: One row per series with verdict, gain, the simple rule it is
            compared with, the number of rows, the rows still missing, whether
            it was tested itself, and an answer in words.
        times: Estimated time on this computer of auto for each quality, and
            of Predictor.fit for each preset. None if it was not asked for.
        notes: What to keep in mind.
    """

    verdict: str
    gain: float
    low: float
    high: float
    table: pd.DataFrame
    times: pd.DataFrame | None
    notes: tuple[str, ...]
    _answer: str = dataclasses.field(repr=False)

    def report(self) -> str:
        """Answers in a few sentences, for all series and for odd ones."""
        lines = [self._answer]
        if len(self.table) > 1:
            lines += words.groups(self.table)
        lines += self.notes
        if self.times is not None:
            lines += ["", "Automatic mode on this computer would take"]
            lines += [
                f"  {row.time} with quality {row.setting}"
                for row in self.times.itertuples()
                if row.run == "auto"
            ]
        return "\n".join(lines)

    def __str__(self):
        return self.report()


def _verdict(low: float, high: float) -> str:
    """Judges a range of gains."""
    if low >= _WORTH:
        return words.YES
    return words.MAYBE if high > _WORTH else words.HARD


def _doubt(gains: pd.DataFrame) -> pd.Series:
    """Measures how far the gain on a few later dates may be off.

    The spread between dates counts for the tests and for four more dates.
    """
    return gains.std() * np.sqrt(1 / len(gains) + 1 / 4)


def _ranges(found: tests.Tests) -> tuple[str, float, float]:
    """Returns the better simple rule, the gain over it and its width."""
    dates = found.errors.groupby("origin").sum()
    rule = dates[found.simple].sum().idxmin()
    size = dates[rule].mean()
    if not size:
        return rule, np.nan, np.nan
    gains = (dates[[rule]].to_numpy() - dates[["chosen"]]) / size
    width = _doubt(gains)["chosen"]
    return rule, float(gains["chosen"].mean()), max(_LEAST_WIDTH, float(width))


def _own(found: tests.Tests, overall: float) -> pd.DataFrame:
    """Returns the rule and gain of each tested series.

    One series has few tests. The less the series differ beyond the noise of
    their tests, the closer each gain is drawn to that of all.
    """
    means = found.errors.groupby("unique_id").mean()
    rule = means[found.simple].idxmin(axis=1)
    size = means[found.simple].min(axis=1)
    size = size.where(size > 0)
    gain = (1 - means["chosen"] / size).clip(-1, 1)
    errors = found.errors.unstack("unique_id")
    saved = pd.DataFrame(
        {
            name: (errors[rule[name]][name] - errors["chosen"][name])
            / size[name]
            for name in means.index
        }
    )
    noise = float((_doubt(saved) ** 2).median())
    real = max(0.0, float(gain.var()) - noise) if len(gain) > 1 else 1.0
    share = real / (real + noise) if real + noise > 0 else 0.0
    likely = share * gain + (1 - share) * overall
    # Promise nothing to a series whose own tests show no gain.
    likely = likely.where(gain > 0, likely.clip(upper=_WORTH))
    return pd.DataFrame({"rule": rule, "gain": likely})


def _judge(row, noise: bool, needed: int) -> str:
    """Judges one series."""
    if row.constant:
        return words.CONSTANT
    if row.rows < needed:
        return words.SHORT
    if noise:
        return words.NOISE
    if not np.isfinite(row.gain):
        return words.HARD
    return _verdict(row.gain - _WORTH, row.gain + _WORTH)


def _series(data, sizes, found, overall, task, names) -> pd.DataFrame:
    """Judges every series, by its own tests or by those of the others."""
    rule, gain = overall
    groups = data.groupby("unique_id")["y"]
    table = pd.DataFrame({"rows": sizes, "constant": groups.nunique() < 2})
    own = pd.DataFrame(
        {"rule": pd.Series(dtype=str), "gain": pd.Series(dtype=float)}
    )
    level = pd.Series(dtype=bool)
    if found is not None and len(found.errors):
        own, level = _own(found, gain), tests.beats_level(found)
    table["tested"] = table.index.isin(own.index)
    table["gain"] = own["gain"].reindex(table.index).fillna(gain)
    table["rule"] = own["rule"].reindex(table.index).fillna(rule)
    values = {name: rows.to_numpy() for name, rows in groups}
    noise = [
        not level.get(name, False)
        and tests.random_like(values[name], task.season)
        for name in table.index
    ]
    verdicts = [
        _judge(row, odd, task.needed)
        for row, odd in zip(table.itertuples(), noise)
    ]
    more = (task.needed - table["rows"]).clip(lower=0)
    table = table.assign(
        verdict=verdicts,
        more_rows=more,
        reference=table["rule"].map(names),
        gain=table["gain"].where(~table["constant"] & (more == 0)),
    )
    return table.rename_axis("unique_id").reset_index()


def _summary(table, found, overall, task, freq, names):
    """Turns the tests into one verdict with an answer in words."""
    rule, gain, width = overall
    if (table["verdict"] == words.CONSTANT).all():
        return words.CONSTANT, "The values never change, so repeat them."
    if found is None:
        count = table["more_rows"].min()
        text = (
            f"Too little history: {count:,} more {plain.unit(count, freq)} "
            "needed to test a forecast of "
            f"{task.horizon:,} {plain.unit(task.horizon, freq)}."
        )
        return words.SHORT, text
    if not np.isfinite(gain):
        return words.HARD, words.overall(words.HARD, 0, 0, names[rule])
    tested = table[table["tested"]]
    if (tested["verdict"] == words.NOISE).mean() > 0.5:
        text = (
            "Mostly noise: use the average of the past. No model will do "
            "better."
        )
        if gain > _WORTH:
            text += (
                f" That average is about {words.rounded(gain)}% better than "
                f"repeating {names[rule]}."
            )
        return words.NOISE, text
    low, high = gain - width, gain + width
    verdict = _verdict(low, high)
    return verdict, words.overall(verdict, low, high, names[rule])


def _notes(clean: CleanData, sizes, found, task) -> list[str]:
    """Collects what limits the answer."""
    lines = []
    if found is not None and len(found.errors):
        count = found.errors.index.get_level_values(0).nunique()
        total = f" of {len(sizes):,}" if count < len(sizes) else ""
        lines.append(
            f"Based on {count:,}{total} series and {found.dates} past dates."
        )
        if _young(clean.data["ds"], task.season):
            lines.append(
                "With less than two years of history, no method can learn how "
                "the time of year matters."
            )
    if len(clean.changes):
        lines.append(
            f"{len(clean.changes):,} values were repaired first. See "
            "forecast.clean_data."
        )
    return lines


def _young(dates: pd.Series, season: int) -> bool:
    """Tells whether a yearly pattern may exist that the past can't show."""
    if season in _YEARLY or not pd.api.types.is_datetime64_any_dtype(dates):
        return False
    return (dates.max() - dates.min()).days < 2 * 365


def _inputs(clean: CleanData, known) -> pd.DataFrame:
    """Keeps the target with the inputs that are known ahead."""
    rows = clean.data.dropna(subset="y").reset_index(drop=True)
    missing = set(known).difference(rows)
    if missing:
        raise ValueError(f"The table lacks the known inputs {sorted(missing)}")
    for name in known:
        try:
            rows[name] = pd.to_numeric(rows[name]).astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"The known input {name!r} must hold numbers"
            ) from error
    if known and "known_at" not in rows:
        whole = pd.api.types.is_integer_dtype(rows["ds"])
        early = 1 if whole else pd.Timedelta(1, "D")
        rows["known_at"] = rows["ds"].min() - early
    return rows[["unique_id", "ds", "y", *known, *["known_at"][: len(known)]]]


def can_predict(
    data: DataSource | CleanData,
    horizon: int | str,
    *,
    target: str | list[str] | None = None,
    date: str | list[str] | None = None,
    series: str | list[str] | None = None,
    known: abc.Sequence[str] = (),
    freq: str | int | None = None,
    times: bool = True,
    seed: int = 0,
) -> Predictability:
    """Estimates how good a forecast can get, before any real training.

    A few quick methods forecast past dates of up to 50 series. Their error is
    compared with that of repeating the last value or the last season, which
    costs nothing. A full training usually ends up close to the best of them.

    Args:
        data: File or table with any column names, or the result of
            clean_data. Messy values are repaired first.
        horizon: Number of periods, or a time such as "4 weeks" or "1 month",
            counted from the last date with a value.
        target: Column to forecast. Found by default, as in auto.
        date: Column with dates, or the year, month and day columns.
        series: Columns that name a series, such as store and product. Pass
            an empty list to treat all rows as one series.
        known: Numeric columns that are known for future dates, such as a
            planned price.
        freq: Calendar of the rows, by default the usual distance of dates.
        times: Whether to estimate how long training takes. It takes most of
            the time of this function.
        seed: Seed for the choice of series if there are more than 50.

    Returns:
        A verdict for all series together and for each, with the training
        times. Print it to read the answer.

    Raises:
        ValueError: If a column can't be found or the dates do not fit a
            calendar.
    """
    known, clean, told = tuple(known), data, ""
    if not isinstance(data, CleanData):
        chosen = {"target": target, "date": date, "series": series}
        clean, told = _auto_read.read(data, {**chosen, "freq": freq})
    rows = _inputs(clean, known)
    options = {
        "freq": clean.freq,
        "known": known,
        "max_gap": clean.longest_gap,
    }
    periods = _auto_horizon.count(horizon, clean.freq, rows["ds"].max())
    task = tests.Task(periods, tests.season(clean.freq), options)
    names = {
        "naive": plain.season_ago(1, clean.freq),
        "seasonal": plain.season_ago(task.season, clean.freq),
    }
    sizes = rows.groupby("unique_id").size()
    sample, dates = tests.pick(rows, sizes, task, seed)
    found, overall = None, ("naive", np.nan, np.nan)
    if len(sample):
        found = tests.run(sample, dates, task)
        if len(found.errors):
            overall = _ranges(found)
    table = _series(rows, sizes, found, overall[:2], task, names)
    verdict, answer = _summary(table, found, overall, task, clean.freq, names)
    table["answer"] = [
        words.each(row, clean.freq) for row in table.itertuples()
    ]
    shown = ["unique_id", "verdict", "gain", "reference", "rows", "more_rows"]
    _, gain, width = overall
    return Predictability(
        verdict,
        gain,
        gain - width,
        gain + width,
        table[[*shown, "tested", "answer"]],
        _timed(rows, sample, task) if times and len(sample) else None,
        tuple(_notes(clean, sizes, found, task) + [told] * bool(told)),
        answer,
    )


def _timed(rows, sample, task: tests.Task) -> pd.DataFrame:
    """Estimates the training times in seconds and words."""
    table = _early_times.seconds(
        rows, task.horizon, task.options, sample, task.season
    )
    return table.assign(time=table["seconds"].map(plain.duration))
