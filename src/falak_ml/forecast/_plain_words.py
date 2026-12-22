# SPDX-License-Identifier: SUL-1.0
"""Write numbers the way people say them."""


def number(value: float) -> str:
    """Drops decimals from large numbers and keeps three digits of small."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.3g}"


def signed(value: float) -> str:
    """Writes a difference with its sign."""
    sign = "+" if value > 0 else ""
    return f"{sign}{number(value)}"


def percent(share: float) -> str:
    """Rounds a share to whole percents without turning a little into none."""
    share = abs(share)
    return "less than 1%" if 0 < share < 0.01 else f"{share:.0%}"


def listed(items: list[str], shown: int = 3) -> str:
    """Joins names in a sentence and counts those that don't fit."""
    if len(items) > shown:
        items = [*items[:shown], f"{len(items) - shown:,} more"]
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def season_ago(season: int) -> str:
    """Names the forecast that repeats the value from one season before."""
    if season == 1:
        return "the last value"
    names = {5: "last week", 7: "last week", 24: "yesterday"}
    names |= {4: "last year", 12: "last year"}
    return names.get(season, "the last season")


_UNITS = {
    "min": "minute",
    "h": "hour",
    "D": "day",
    "B": "working day",
    "W": "week",
    "M": "month",
    "MS": "month",
    "ME": "month",
    "Q": "quarter",
    "QS": "quarter",
    "QE": "quarter",
    "Y": "year",
    "YS": "year",
    "YE": "year",
}


def unit(count: int, freq: str | int) -> str:
    """Names the periods of a calendar, such as days for a count of 28."""
    name = _UNITS.get(str(freq).split("-", maxsplit=1)[0], "period")
    return name if count == 1 else f"{name}s"


def duration(seconds: float) -> str:
    """Rounds a time to what an estimate can promise."""
    if seconds < 10:
        return "a few seconds"
    for size, name in ((1, "second"), (60, "minute"), (3_600, "hour")):
        count = seconds / size
        if count < 55 or name == "hour":
            break
    if count < 1.5:
        return "about an hour" if name == "hour" else "about a minute"
    if count >= 100:
        return f"about {count / 24:,.0f} days"
    step = 1 if count < 10 else 5
    return f"about {step * round(count / step):,} {name}s"
