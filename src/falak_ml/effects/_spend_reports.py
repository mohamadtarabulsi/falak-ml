# SPDX-License-Identifier: SUL-1.0
"""Tables and plain sentences about marketing spend."""

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.effects import _spend_fit
from falak_ml.effects import _wording


def quantiles(draws: np.ndarray, level: float):
    """Returns the average and both ends of the range of every column."""
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return draws.mean(axis=0), low, high


def _learned(fit: _spend_fit.Fit) -> np.ndarray:
    """Returns how much the sales narrowed down each channel, 0 to 1."""
    # The spread of a normal distribution that is cut at zero.
    before = fit.assumed * np.sqrt(1 - 2 / np.pi)
    return np.clip(1 - fit.size.std(axis=0) / before, 0, 1)


def channels(
    data: _spend_fit.Data, fit: _spend_fit.Fit, level: float
) -> pd.DataFrame:
    """Lists what each channel added and returned."""
    spent = data.spend.sum(axis=0)
    mean, low, high = quantiles(fit.size * len(data), level)
    back = quantiles(fit.size * len(data) / spent, level)
    more = quantiles(fit.next_return(data.spend.mean(axis=0)), level)
    return pd.DataFrame(
        {
            "channel": data.channels,
            "spent": spent,
            "sales_added": mean,
            "added_low": low,
            "added_high": high,
            "return": back[0],
            "return_low": back[1],
            "return_high": back[2],
            "next_return": more[0],
            "next_low": more[1],
            "next_high": more[2],
            "learned": _learned(fit),
        }
    )


def _channel(row, level: float) -> str:
    """Describes one channel in a line."""
    back, more = map(_wording.number, row[["return", "next_return"]])
    ends = _wording.span(row["return_low"], row["return_high"], level)
    name = row["channel"]
    text = (
        f"- {name}: {back} back per 1 spent ({ends}). The next 1 spent brings "
        f"about {more}."
    )
    if row["learned"] < 0.25:
        text += (
            " The sales say almost nothing about this channel, so the range "
            "is mostly an assumption."
        )
    return text


def _tested(board: pd.DataFrame, used: str) -> str:
    """Says whether spend helps to predict later sales."""
    scores = board.set_index("model")["rmse"]
    if "no_effect" not in scores or used not in scores:
        return ""
    ours, without = scores[used], scores["no_effect"]
    text = (
        f"Test on later periods: the usual error is {_wording.number(ours)} "
        f"with spend and {_wording.number(without)} without it."
    )
    if ours < without:
        return text
    return (
        f"{text} Knowing the spend did not help, so treat the returns as "
        "guesses."
    )


def _together(data: _spend_fit.Data) -> list[str]:
    """Names channels whose spend moved alike."""
    lines = []
    ranks = np.corrcoef(stats.rankdata(data.spend, axis=0), rowvar=False)
    ranks = np.atleast_2d(ranks)
    for first, name in enumerate(data.channels):
        for second in range(first):
            if ranks[first, second] > 0.8:
                lines.append(
                    f"- {data.channels[second]} and {name} rose and fell "
                    "together. The data can't tell them apart, only their sum."
                )
    return lines


def explain(data, fit, board, used: str, level: float) -> str:
    """Writes the whole report."""
    table = channels(data, fit, level)
    share = fit.size.sum(axis=1) / data.sales.mean()
    mean, low, high = quantiles(share[:, None], level)
    lines = [
        f"Spend on {_wording.listed(data.channels)} brought about "
        f"{_wording.percent(mean[0])} of sales "
        f"({_wording.span(low[0], high[0], level, _wording.percent)}).",
        "",
        "Return over all spend, counting delayed sales:",
        *[_channel(row, level) for _, row in table.iterrows()],
        "",
        _tested(board, used),
        "",
        "Watch out:",
        "- These numbers come from watching, not from an experiment. If you "
        "spend more when you expect to sell more anyway, the returns look too "
        "high, and nothing in the data shows it.",
        "- A channel is assumed never to lower sales, so its range stays above "
        "zero even if it does nothing.",
        "- To be sure, switch a channel off in some regions with "
        "plan_region_test and pass the result as known.",
    ]
    if len(data) * data.days < 700:
        lines.append(
            "- With less than two years of data, seasons and spend are hard "
            "to tell apart."
        )
    lines += _together(data)
    for name, (least, most) in data.known.items():
        lines.append(
            f"- {name} was held near your measured return of "
            f"{_wording.number(least)} to {_wording.number(most)}."
        )
    return "\n".join(lines)
