# SPDX-License-Identifier: SUL-1.0
"""Check whether any model beats repeating the last released value."""

from collections import abc
import dataclasses
import numbers

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import dates
from falak_ml.forecast import loss_tests

_METRICS = {"mae": "absolute_error", "mse": "squared_error", "smape": "smape"}
_KEYS = ["origin", "horizon", "unique_id"]
_FEWEST = 8


@dataclasses.dataclass(frozen=True, eq=False)
class NoChangeReport:
    """Paired comparisons of every model with an unchanged value.

    Attributes:
        table: One row per model ordered by loss. skill is the share of the
            no-change loss that the model removes. status is better, worse,
            unclear, identical or too_few.
        verdict: The result in one or two sentences.
        winners: Models with status better, starting with the lowest loss.
    """

    table: pd.DataFrame
    verdict: str
    winners: tuple[str, ...]

    def __str__(self) -> str:
        columns = ["model", "loss", "no_change", "skill", "p_holm", "status"]
        table = self.table[columns].to_string(
            index=False, float_format="{:.4g}".format
        )
        return f"{self.verdict}\n\n{table}"


def _unchanged(frame, target, metric):
    """Adds the no-change forecast as one more model on the same rows."""
    if metric not in _METRICS:
        raise ValueError(f"Expected metric in {list(_METRICS)}")
    if not isinstance(frame, pd.DataFrame) or not {
        "model",
        "reference",
        *_KEYS,
    }.issubset(frame):
        raise ValueError("Expected backtest rows with model and reference")
    if frame.empty:
        raise ValueError("Expected at least one historical forecast")
    if "sample" in frame or "quantile" in frame:
        raise ValueError("Expected point forecasts")
    name = "no_change"
    while (frame["model"] == name).any():
        name += "_"
    rows = frame.drop_duplicates(_KEYS).copy()
    if target == "level":
        rows["prediction"] = rows["reference"]
    elif target == "change":
        rows["prediction"] = 0.0
    else:
        raise ValueError('Expected target to be "level" or "change"')
    frame = frame.astype({"model": object})
    rows["model"] = name
    return pd.concat([frame, rows], ignore_index=True), name


def _pairs(rows, name, metric):
    """Joins the losses of each model and no change on the same targets.

    Series may miss some dates, such as stocks that were delisted, as long as
    every model forecasts the same targets.
    """
    scored = dates.date_scores(rows).rename(columns={_METRICS[metric]: "loss"})
    losses = scored[["model", "ds", *_KEYS, "loss"]]
    unchanged = losses["model"] == name
    pairs = losses[~unchanged].merge(
        losses.loc[unchanged, [*_KEYS, "loss"]].rename(
            columns={"loss": "reference_loss"}
        ),
        on=_KEYS,
        validate="m:1",
    )
    if (pairs["model"].value_counts() != unchanged.sum()).any():
        raise ValueError("Expected every model to forecast the same targets")
    return pairs.assign(gap=pairs["loss"] - pairs["reference_loss"])


def summarize(rows, confidence):
    """Summarizes the losses of one model at every forecast date."""
    table = rows.groupby("origin", as_index=False, observed=True).agg(
        ds=("ds", "max"),
        loss=("loss", "mean"),
        no_change=("reference_loss", "mean"),
        gap=("gap", "mean"),
    )
    gaps = table["gap"].to_numpy(dtype=float)
    shared = loss_tests.overlap(table["origin"], table["ds"])
    loss, unchanged = table["loss"].mean(), table["no_change"].mean()
    result = {
        "origins": len(gaps),
        "loss": loss,
        "no_change": unchanged,
        "skill": 1 - loss / unchanged if unchanged > 0 else np.nan,
        "gap": gaps.mean(),
        "lower": np.nan,
        "upper": np.nan,
        "p_value": np.nan,
        "status": "unclear",
    }
    if not gaps.any():
        result["status"] = "identical"
    elif len(gaps) < max(_FEWEST, 4 * (shared + 1)):
        result["status"] = "too_few"
    else:
        error, degrees = loss_tests.cosine_error(gaps, shared)
        margin = stats.t.ppf((1 + confidence) / 2, degrees) * error
        distance = abs(gaps.mean()) / error if error > 0 else np.inf
        result.update(
            lower=gaps.mean() - margin,
            upper=gaps.mean() + margin,
            p_value=float(2 * stats.t.sf(distance, degrees)),
        )
    return result


def decide(table, confidence):
    """Corrects p-values for the number of models before naming winners."""
    tested = table["p_value"].notna()
    table["p_holm"] = np.nan
    if tested.any():
        adjusted = loss_tests.holm(table.loc[tested, "p_value"].to_numpy())
        table.loc[tested, "p_holm"] = adjusted
    clear = table["p_holm"] < 1 - confidence
    table.loc[clear & (table["gap"] < 0), "status"] = "better"
    table.loc[clear & (table["gap"] > 0), "status"] = "worse"


def _percent(row):
    """Describes the size of a gain or loss in words."""
    if not np.isfinite(row.skill):
        return "different from a perfect no-change forecast"
    side = "lower" if row.skill > 0 else "higher"
    return f"{abs(row.skill):.1%} {side}"


def _verdict(table, metric):
    """States the outcome for the reader of a leaderboard."""
    count = int(table["origins"].iloc[0])
    winners = table[table["status"] == "better"]
    if len(winners):
        best = winners.iloc[0]
        text = (
            f"{best.model} beats the no-change forecast. Its {metric} is "
            f"{_percent(best)} over {count} forecast dates "
            f"(adjusted p = {best.p_holm:.2g})."
        )
        if len(winners) > 1:
            text += f" {len(winners)} models beat it in total."
        return text
    if (table["status"] == "identical").all():
        return "Every model repeats the last value."
    if (table["status"] == "too_few").any():
        return (
            f"{count} forecast dates are too few to tell whether any model "
            "beats the no-change forecast. Use more windows, at least "
            f"{_FEWEST} that don't overlap."
        )
    best = table[table["status"] != "identical"].iloc[0]
    return (
        f"No model clearly beats the no-change forecast over {count} "
        f"forecast dates. The closest is {best.model}, whose {metric} is "
        f"{_percent(best)} (adjusted p = {best.p_holm:.2g})."
    )


def closest(metric) -> str:
    """Returns the loss here that is nearest to a predictor's metric."""
    names = {"rmse": "mse", "rmsse": "mse", "smape": "smape"}
    return names.get(metric, "mae") if isinstance(metric, str) else "mae"


def compare_no_change(
    frame: pd.DataFrame,
    *,
    metric: str = "mae",
    target: str = "level",
    confidence: float = 0.95,
    models: abc.Sequence[str] | None = None,
) -> NoChangeReport:
    """Tests every model against repeating the last released value.

    Prices often move so randomly that no model beats an unchanged value.
    The test averages each model's losses over series and leads, then
    allows for serial dependence and for the number of models compared.

    Args:
        frame: Rows from backtest, the backtest of run or a predictor's
            validation_predictions.
        metric: Loss to compare, mae, mse or smape.
        target: Use "change" when the target is itself a change, such as a
            daily return. No change then means a forecast of zero.
        confidence: Level strictly between zero and one for the interval of
            each gap and for calling a model better or worse.
        models: Names to compare. Defaults to every model in frame.

    Returns:
        A report with a verdict in words and one row per model.

    Raises:
        ValueError: Missing columns, unequal forecast dates across models,
            unknown names or invalid options.
    """
    if (
        not isinstance(confidence, numbers.Real)
        or not 0 < float(confidence) < 1
    ):
        raise ValueError("Expected confidence strictly between zero and one")
    rows, name = _unchanged(frame, target, metric)
    if models is not None:
        unknown = set(models).difference(frame["model"])
        if isinstance(models, str) or not models or unknown:
            raise ValueError(f"Expected models from frame, not {models!r}")
        rows = rows[rows["model"].isin([*models, name])]
    pairs = _pairs(rows, name, metric)
    table = pd.DataFrame(
        {"model": model, **summarize(group, float(confidence))}
        for model, group in pairs.groupby("model", observed=True, sort=False)
    )
    table = table.sort_values("loss", kind="stable", ignore_index=True)
    decide(table, float(confidence))
    order = [*table.columns.drop("status"), "status"]
    table = table[order]
    winners = table.loc[table["status"] == "better", "model"]
    return NoChangeReport(table, _verdict(table, metric), tuple(winners))
