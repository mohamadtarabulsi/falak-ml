# SPDX-License-Identifier: SUL-1.0
"""Choose every setting of a forecast from the table itself."""

import dataclasses
import math
from typing import Any

import pandas as pd

from falak_ml.forecast import _auto_engine as engine
from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_history
from falak_ml.forecast import _auto_horizon
from falak_ml.forecast import _auto_inputs
from falak_ml.forecast import _auto_network
from falak_ml.forecast import _auto_openings
from falak_ml.forecast import _auto_table
from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import cleaning
from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast.settings import Settings

PRESETS = {
    "fast": ("medium_quality", "pretrained_fast"),
    "balanced": ("high_quality", "pretrained"),
    "best": ("best_quality", "best"),
}
# The setting that trains again for the full trust report.
CHECKED = "best"
# Series above which a separate search for each one takes too long.
_MANY = 2_000
# Fewest past dates, most past dates, and outcomes worth waiting for.
_WINDOWS = 5
_CALIBRATION = 8
_MOST_WINDOWS = 20
_OUTCOMES = 60
# Fewest rows to learn from before the first past date.
_TRAINING = 4
_MOSTLY_ZERO = 0.5
# Share of outcomes that a range should hold.
LEVEL = 0.8
# Models made for demand that comes now and then.
_SPARSE = ["croston_sba", "tsb", "imapa"]
_ADDED = set(
    "sales demand units quantity qty orders revenue amount visitors visits "
    "traffic passengers count paid spent spend income turnover profit "
    "total".split()
)


@dataclasses.dataclass
class Plan:
    """Settings chosen so far, each with its reason.

    Attributes:
        values: Chosen value of each setting.
        reasons: Why each value was chosen.
        fixed: Settings that the user already made.
        repairs: Repairs that may be chosen for the table.
    """

    values: dict[str, Any] = dataclasses.field(default_factory=dict)
    reasons: dict[str, str] = dataclasses.field(default_factory=dict)
    fixed: dict[str, Any] = dataclasses.field(default_factory=dict)
    repairs: tuple[str, ...] = cleaning.AUTO

    def put(self, name: str, value: Any, reason: str) -> Any:
        """Stores a choice, unless the user already made it."""
        if name in self.fixed:
            value, reason = self.fixed[name], "you chose it"
        self.values[name], self.reasons[name] = value, reason
        return value

    def settings(self) -> Settings:
        """Returns the finished settings."""
        return Settings(**self.values)

    def table(self, settings: Settings) -> pd.DataFrame:
        """Lists every setting with its reason."""
        found = []
        for name, value in dataclasses.asdict(settings).items():
            reason = self.reasons[name]
            if value != self.values[name]:
                reason = "only inputs that lower the error on past dates stay"
            found.append((name, value, reason))
        return pd.DataFrame(found, columns=["setting", "value", "reason"])


def combination(target: list[str], table: pd.DataFrame) -> tuple[str, str]:
    """Decides whether rows of the same period add up."""
    found = {word for name in target for word in _column_roles.words(name)}
    if target == [_column_roles.COUNT]:
        return "sum", "the rows of a period are counted"
    if found & _ADDED:
        return "sum", "several rows share a date, and amounts add up"
    values = _messy_text.plain_numbers(table["y"]).dropna()
    if len(values) and (values >= 0).all() and (values % 1 == 0).all():
        return "sum", "several rows share a date, and counts add up"
    return "mean", "several rows share a date, and this is not an amount"


def _merged(table: pd.DataFrame, freq: str | int) -> dict[str, str]:
    """Explains what happens to columns that differ within a period."""
    skipped = {}
    for name in _auto_table.mixed(table, freq):
        few = table[name].nunique() <= len(table) / _column_roles.FEWEST
        skipped[name] = (
            f"all are combined. Pass series={name!r} to forecast each one"
            if few
            else "not used, as it differs between the rows of one period"
        )
    return skipped


def _stock(frame: pd.DataFrame, keys: dict) -> tuple[str | None, str]:
    """Finds the units left, which tell an empty shelf from a quiet day."""
    targets = _column_roles.many(keys["target"])
    used = [*_column_roles.many(keys["date"]), *targets, *keys["series"]]
    name = _column_roles.stock(frame.drop(columns=used))
    if name is None or len(targets) > 1:
        return None, "no column shows the units left"
    return name, "a sale that emptied the shelf says less than was wanted"


def _repairs(table: pd.DataFrame, allowed) -> tuple[list[str], str]:
    """Returns the repairs that are safe for a table, and why."""
    usual = cleaning.usual(table)
    fix = [name for name in usual if name in allowed]
    reason = "repairs only what is nearly certain"
    if "duplicates" not in usual:
        reason += ". Equal rows count as separate sales"
    return fix, reason


def _joined(plan: Plan, table: pd.DataFrame, freq) -> tuple:
    """Chooses how rows of one period become one, and what no rows mean."""
    combine, reason = None, "every date appears once in each series"
    if "combine" not in plan.fixed:
        if _auto_table.repeated(table, freq):
            targets = _column_roles.many(plan.values["target"])
            combine, reason = combination(targets, table)
        elif single := _auto_table.moved(table, freq):
            combine, reason = "mean", single
    combine = plan.put("combine", combine, reason)
    value, reason = None, "periods without rows count as missing"
    if combine == "sum":
        value, reason = 0.0, "no rows in a period mean that nothing happened"
    return combine, plan.put("empty", value, reason)


def rows(
    plan: Plan, frame: pd.DataFrame
) -> tuple[cleaning.CleanData, dict[str, str]]:
    """Chooses the columns, the calendar and the repairs."""
    if "series" in plan.fixed:
        plan.fixed["series"] = _column_roles.many(plan.fixed["series"])
    chosen = {name: plan.fixed.get(name) for name in ("date", "target")}
    roles = _column_roles.find(frame, **chosen, series=plan.fixed.get("series"))
    for name in ("date", "target", "series"):
        plan.put(name, getattr(roles, name), roles.reasons[name])
    keys = {name: plan.values[name] for name in ("date", "target", "series")}
    frame = _auto_table.counted(frame, keys["target"])
    table = _auto_table.shape(frame, **keys)[0]
    freq = _auto_table.periods(table, plan.fixed.get("freq"))
    combine, empty = _joined(plan, table, freq)
    fix = plan.put("fix", *_repairs(table, plan.repairs))
    stock = plan.put("stock", *_stock(frame, keys))
    options = {**keys, "freq": freq, "empty": empty, "fix": fix}
    result = engine.clean(frame, **options, combine=combine, stock=stock)[0]
    plan.put("freq", result.freq, "the usual distance between dates")
    skipped = {stock: "used only to find days that sold out"} if stock else {}
    return result, (_merged(table, result.freq) if combine else {}) | skipped


def history(plan: Plan, data: pd.DataFrame, published: bool) -> pd.DataFrame:
    """Chooses how to treat pauses and series that stopped."""
    freq = plan.values["freq"]
    period = 1 if isinstance(freq, int) else _predictor_presets.season(freq)
    season = plan.put("season", period, "the usual cycle of this calendar")
    shut = _auto_dates.closed(data, freq)
    limit = _auto_history.limit(freq, season, shut)
    longest = plan.fixed.get("max_gap", limit)
    if plan.put("cut_gaps", True, "a long pause says little about later"):
        data, _ = _auto_history.cut(data, freq, longest)
        data = _auto_openings.cut(data, freq, plan.values["horizon"])[0]
    shape = _auto_history.measure(data, freq)
    ended = shape.behind > longest
    # Keep the limit and not the gaps of today, as later tables have others.
    gap = max(longest, int(shape.table["pause"].max()))
    plan.put("max_gap", gap, "shorter pauses take the values before them")
    reason = f"{int(ended.sum())} series stopped before {day(shape.last)}"
    if not ended.any():
        reason = "all series go on"
    elif published:
        reason += ", and a pretrained model has no use for them"
    keep = plan.put("keep_ended", bool(ended.any()) and not published, reason)
    plan.put("skip_closed", True, "a closed day needs no forecast")
    return _auto_history.stopped(data, freq, plan.values["max_gap"], keep)[0]


@dataclasses.dataclass(frozen=True)
class Dates:
    """Past dates that a history has room for.

    Attributes:
        base: Periods that the first test needs before it.
        room: Separate tests that fit into the history.
        windows: Dates that compare the models.
        ranges: Later dates that measure the range.
    """

    base: int
    room: int
    windows: int
    ranges: int


def past_dates(usual: int, series: int, horizon: int, season: int) -> Dates:
    """Divides the history between comparing models and measuring ranges.

    Args:
        usual: Periods of history of a rather short series.
        series: Number of series.
        horizon: Periods to forecast.
        season: Periods in a season.
    """
    base = max(horizon + season, 2 * horizon, 8)
    room = (usual - base) // horizon
    if room < 1:
        base, room = max(horizon, _TRAINING), 1
    # One short series needs more dates to tell luck from skill.
    wanted = min(math.ceil(_OUTCOMES / (series * horizon)), _MOST_WINDOWS)
    ranges = min(max(wanted, _CALIBRATION), room // 2)
    windows = min(max(wanted, _WINDOWS), room - ranges)
    return Dates(base, room, windows, ranges)


def reach(usual: int) -> int:
    """Returns the longest horizon that so many periods have a test for."""
    return usual // 3 if usual > _TRAINING else 0


def usual_length(data: pd.DataFrame, freq: str | int) -> tuple[int, int]:
    """Counts the periods of a rather short series, and the series."""
    table = _auto_history.measure(data, freq).table
    length = table["end"].max() - table["start"] + 1
    return int(length.quantile(0.25)), len(table)


def tests(
    plan: Plan, data: pd.DataFrame, source: pd.DataFrame | None = None
) -> None:
    """Chooses how many past dates to test on.

    Args:
        plan: Choices so far.
        data: History to learn from.
        source: Rows before long pauses were cut, to explain a short history.

    Raises:
        ValueError: If the history is too short to test a single forecast.
    """
    freq, season = plan.values["freq"], plan.values["season"]
    # A later run of the same settings can have a longer month ahead.
    horizon = _auto_horizon.count(plan.values["horizon"], freq)
    usual, count = usual_length(data, freq)
    dates = past_dates(usual, count, horizon, season)
    if usual < dates.base + horizon:
        problem = (
            f"{usual} periods of history are too few to test a forecast of "
            f"{horizon}. Pass a horizon of at most {reach(usual)}"
        )
        if not reach(usual):
            problem = (
                f"{usual} periods of history are too few to test a forecast. "
                f"At least {_TRAINING + 1} are needed, even for a horizon of 1"
            )
        if source is not None:
            problem += _auto_history.lost(source, data, freq)
        raise ValueError(problem)
    room = f"the history has room for {dates.room} separate tests"
    windows = plan.put("windows", dates.windows, room)
    ranges = plan.put("calibration_windows", dates.ranges, room)
    # Series that are new in a later table may be too short, so always say it.
    plan.put(
        "min_history",
        dates.base + (windows + ranges) * horizon,
        "a shorter series gets a forecast, but no test",
    )


def inputs(
    plan: Plan,
    source: pd.DataFrame,
    data: pd.DataFrame,
    skipped: dict[str, str],
) -> dict[str, str]:
    """Sorts the extra columns and returns the reasons for unused ones."""
    data = data.drop(columns=list(skipped))
    last = data.loc[data["y"].notna(), "ds"].max()
    freq = plan.values["freq"]
    ahead = _auto_dates.ahead(
        source,
        data,
        freq=freq,
        horizon=_auto_horizon.count(plan.values["horizon"], freq, last),
        max_gap=plan.values["max_gap"],
        skip_closed=plan.values["skip_closed"],
    )
    found = _auto_inputs.sort(data, last, ahead)
    reasons = {
        "known": "filled in for every future date",
        "past": "not filled in for every future date, so only the past counts. "
        "Add future rows for what you know ahead",
        "static": "the same number throughout each series",
        "categorical": "the same text throughout each series",
        "flags": "text becomes one 0 or 1 column per word",
    }
    reasons["known"] = ". ".join([reasons["known"], *found.blanks.values()])
    for name, reason in reasons.items():
        value = getattr(found, name)
        plan.put(name, value, reason if value else "no such column")
    return {**skipped, **found.skipped}


def _goal(plan: Plan, data: pd.DataFrame) -> None:
    """Chooses the error to lower from the values of the target."""
    values = data["y"]
    moves = data.groupby("unique_id")["y"].diff(plan.values["season"])
    sparse = (values == 0).mean() >= _MOSTLY_ZERO
    metric, why = "mase", "counts every series alike, large or small"
    if not moves.fillna(0).ne(0).any():
        metric, why = "mae", "every season is the same"
    elif sparse:
        metric, why = "rmsse", "most values are zero, so the average matters"
    plan.put("metric", metric, why)
    more = "made for data with many zeros" if sparse else "none are needed"
    plan.put("models", _SPARSE if sparse else [], more)
    above = (values >= 0).all()
    plan.put(
        "lowest",
        0.0 if above else None,
        "the history never falls below zero" if above else "no limit",
    )


def preset_for(quality: str, count: int, published: bool) -> tuple[str, str]:
    """Returns the preset for a number of series, and the reason."""
    preset = PRESETS[quality][published]
    reason = f"the {quality} setting"
    if published:
        reason += " with the installed Chronos models"
    if count > _MANY and not published:
        preset = "fast"
        reason = f"a search for each of {count:,} series would take too long"
    return preset, reason


def _network(plan: Plan, data: pd.DataFrame) -> None:
    """Adds a new neural network to the comparison if the table is large."""
    values = plan.values
    horizon = _auto_horizon.count(values["horizon"], values["freq"])
    repeats = values["windows"] + values["calibration_windows"]
    if values["models"] or not _auto_network.worthwhile(
        data, horizon, values["freq"], repeats, values["preset"]
    ):
        return
    plan.put(
        "models",
        [_auto_network.NAME],
        "enough rows to also train a new neural network",
    )


def models(
    plan: Plan, data: pd.DataFrame, quality: str, published: bool
) -> dict[str, str]:
    """Chooses the models and how they are judged.

    Returns:
        The reason for leaving out slower models, if they are.
    """
    count = data["unique_id"].nunique()
    plan.put("preset", *preset_for(quality, count, published))
    plan.put("weights", {}, "the best mix on past dates is used")
    _goal(plan, data.dropna(subset="y"))
    _network(plan, data)
    plan.put("level", LEVEL, "holds 8 of 10 outcomes")
    plan.put("time_limit", None, "no limit")
    full = quality == CHECKED
    plan.put(
        "trust",
        "full" if full else "quick",
        f"the {quality} setting" if full else "a full report takes longer",
    )
    if count <= _MANY or published or "preset" in plan.fixed:
        return {}
    reason = plan.reasons["preset"]
    return {"Slower models": f"{reason}. Set preset to high_quality to wait"}
