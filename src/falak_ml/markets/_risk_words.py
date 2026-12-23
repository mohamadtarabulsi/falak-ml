# SPDX-License-Identifier: SUL-1.0
"""Explains the risk of a price in plain sentences."""

import pandas as pd

# Prices that are described in full, and in one line each.
_FULL = 3
_LISTED = 20
_DOUBT = 0.05


def _unit(days: float) -> str:
    """Names a step by its usual length."""
    for longest, name in ((0.9, "step"), (4, "day"), (10, "week")):
        if days < longest:
            return name
    return "month"


def _count(count: int, unit: str) -> str:
    return f"{count:,} {unit}" + ("" if count == 1 else "s")


def _share(value: float) -> str:
    return f"{value:.1%}" if value >= 0.001 else "less than 0.1%"


def _money(value: float) -> str:
    return f"{value:,.4g}" if value < 100 else f"{value:,.2f}"


def _now(facts: pd.Series, unit: str) -> list[str]:
    """Describes the price and how rough it is today."""
    name = facts["name"] or "The price"
    year = facts["rough"] * facts["per_year"] ** 0.5
    calmer = facts["calmer_than"]
    beside = (
        f"calmer than on {calmer:.0%} of its past"
        if calmer >= 0.5
        else f"rougher than on {1 - calmer:.0%} of its past"
    )
    price, last = _money(facts["price"]), pd.Timestamp(facts["to"]).date()
    steps, rough = _count(facts["steps"], unit), facts["rough"]
    return [
        f"{name} is {price} on {last}, after {steps}.",
        f"- It moves about {rough:.1%} per {unit} now, or {year:.0%} per year. "
        f"That is {beside}.",
    ]


def _coming(rows: pd.DataFrame, unit: str) -> list[str]:
    """Describes the losses for each distance ahead."""
    lines = ["", "How much could be lost:"]
    for _, row in rows.iterrows():
        few, rare = _share(row["loss_5%"]), _share(row["loss_1%"])
        time, mean = _count(int(row["ahead"]), unit), _share(row["beyond_1%"])
        lines.append(
            f"- After {time}: more than {few} one time in 20, and more than "
            f"{rare} one time in 100, then {mean} on average."
        )
    last = rows.iloc[-1]
    chances = [
        f"{level} lower {_share(last[name])}"
        for level, name in (
            ("5%", "falls_5%"),
            ("10%", "falls_10%"),
            ("20%", "falls_20%"),
        )
    ]
    within = _count(int(last["ahead"]), unit)
    lines.append(
        f"- Chance to close at some point within {within}: "
        + ", ".join(chances)
        + "."
    )
    return lines


def _past(facts: pd.Series, unit: str) -> list[str]:
    """Describes how often losses passed the lines."""
    tested = int(facts["tested"])
    parts, odd = [], []
    for level, words in (("5%", "one in 20"), ("1%", "one in 100")):
        expected = tested * float(level[:-1]) / 100
        passed = int(facts[f"passed_{level}"])
        parts.append(f"{passed} went past the {words} line, {expected:.0f} due")
        if facts[f"chance_{level}"] < _DOUBT:
            odd.append(passed > expected)
    verdict = "That fits."
    if odd:
        way = "low, so expect worse" if any(odd) else "on the careful side"
        verdict = f"So the losses above may be {way}."
    return [
        "",
        f"Was it right before? In the last {tested:,} {unit}s, each judged "
        "only by those before it:",
        f"- {parts[0]}, and {parts[1]}. {verdict}",
    ]


def _worst(facts: pd.Series, falls: pd.DataFrame) -> list[str]:
    """Describes the deepest fall and where the price is now."""
    if falls.empty:
        return []
    deep = falls.iloc[0]
    start, end = pd.Timestamp(deep["from"]), pd.Timestamp(deep["to"])
    fall, below = deep["fall"], facts["below_high"]
    line = f"- The deepest fall was {fall:.0%}, from {start.date()} to "
    line += f"{end.date()}. "
    if pd.isna(deep["back"]):
        line += "It hasn't come back since."
    else:
        back = (pd.Timestamp(deep["back"]) - end).days
        line += f"It took {back:,} days to come back."
    return [
        "",
        "The past:",
        line,
        f"- Now it is {below:.0%} below its highest.",
    ]


def _phase(facts: pd.Series, phases: pd.DataFrame, unit: str) -> list[str]:
    """Describes the phase of today and how long such phases last."""
    if phases.empty:
        return []
    now = phases.iloc[-1]
    kind, start = now["phase"], pd.Timestamp(now["from"]).date()
    calm, rough = facts["calm_lasts"], facts["rough_lasts"]
    share = phases.groupby("phase")["steps"].sum() / phases["steps"].sum()
    steps, part = _count(int(now["steps"]), unit), share.get("rough", 0)
    return [
        f"- It has been {kind} since {start}, for {steps}. Calm phases last "
        f"{calm:,.0f} {unit}s on average and rough ones {rough:,.0f}. "
        f"{part:.0%} of the past was rough.",
    ]


def _line(facts: pd.Series, rows: pd.DataFrame, unit: str) -> str:
    """Describes one of many prices."""
    parts = [
        f"{_share(loss)} after {_count(int(count), unit)}"
        for count, loss in rows[["ahead", "loss_1%"]].iloc[[0, -1]].to_numpy()
    ]
    name, deepest = facts["name"], facts["deepest"]
    both = ", ".join(dict.fromkeys(parts))
    return f"- {name}: {both}. Deepest fall so far {deepest:.0%}."


def _many(
    prices: pd.DataFrame, ahead: pd.DataFrame, falls: pd.DataFrame
) -> list[str]:
    """Lists many prices, the riskiest first."""
    deepest = falls.groupby("name")["fall"].max()
    prices = prices.assign(deepest=prices["name"].map(deepest).fillna(0))
    last = ahead[ahead["ahead"] == ahead["ahead"].max()].set_index("name")
    order = last["loss_1%"].sort_values(ascending=False).index
    lines = ["Losses that one time in 100 is worse than, the riskiest first:"]
    prices = prices.set_index("name", drop=False)
    for name in order[:_LISTED]:
        facts = prices.loc[name]
        rows = ahead[ahead["name"] == name]
        lines.append(_line(facts, rows, _unit(facts["step_days"])))
    if len(order) > _LISTED:
        lines.append(f"- {len(order) - _LISTED:,} more are in the tables.")
    return [*lines, ""]


def report(
    prices: pd.DataFrame,
    ahead: pd.DataFrame,
    falls: pd.DataFrame,
    phases: pd.DataFrame,
    notes: tuple[str, ...],
) -> str:
    """Writes the report.

    Args:
        prices: Facts per price.
        ahead: Losses per price and distance.
        falls: Deepest falls per price, the deepest first.
        phases: Calm and rough phases per price.
        notes: What was left out or looked odd.
    """
    lines = []
    if len(prices) > _FULL:
        lines += _many(prices, ahead, falls)
    else:
        for _, facts in prices.iterrows():
            unit, name = _unit(facts["step_days"]), facts["name"]
            lines += [
                *_now(facts, unit),
                *_phase(facts, phases[phases["name"] == name], unit),
                *_coming(ahead[ahead["name"] == name], unit),
                *_past(facts, unit),
                *_worst(facts, falls[falls["name"] == name]),
                "",
            ]
    ways = ", ".join(prices["way"].unique())
    lines += [
        "What this rests on:",
        *(f"- {note}" for note in notes),
        f"- How rough a day will be, judged by: {ways}. That was the most "
        "exact way on days it hadn't seen.",
        "- It doesn't say if the price rises or falls. A price can also do "
        "what it never did before.",
    ]
    return "\n".join(lines)
