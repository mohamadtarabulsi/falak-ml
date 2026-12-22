# SPDX-License-Identifier: SUL-1.0
"""Says how much accuracy the backup model for missing inputs costs."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast import no_change

_KEYS = ["origin", "unique_id", "ds"]


@dataclasses.dataclass(frozen=True, eq=False)
class FallbackReport:
    """Compares the main and the backup model on the same past dates.

    Attributes:
        verdict: The result in words.
        extra: Share of the main model's error that the backup adds. It is
            negative if the backup did better.
        table: Mean absolute error of both models by periods ahead, and the
            share that the backup adds.
    """

    verdict: str
    extra: float
    table: pd.DataFrame

    def __str__(self):
        shown = self.table.to_string(index=False, float_format="{:.3g}".format)
        return f"{self.verdict}\n\n{shown}"


def _errors(state) -> pd.DataFrame:
    """Joins the absolute errors of both models on past dates."""
    if state.validation.empty or state.backup.validation.empty:
        raise ValueError(
            "No past forecasts to compare. Train with fit, which tests on "
            "past dates, instead of fit_single"
        )
    main, backup = (
        rows[rows["model"] == "ensemble"]
        for rows in (state.validation, state.backup.validation)
    )
    rows = main.merge(
        backup[[*_KEYS, "prediction"]].rename(columns={"prediction": "backup"}),
        on=_KEYS,
        validate="1:1",
    )
    rows = rows.assign(
        reference_loss=(rows["prediction"] - rows["actual"]).abs(),
        loss=(rows["backup"] - rows["actual"]).abs(),
    )
    return rows.assign(gap=rows["loss"] - rows["reference_loss"])


def _table(rows: pd.DataFrame) -> pd.DataFrame:
    """Averages the errors by periods ahead."""
    errors = pd.DataFrame(
        {
            "horizon": rows["horizon"].astype(object),
            "error": rows["reference_loss"],
            "backup_error": rows["loss"],
        }
    )
    both = pd.concat([errors.assign(horizon="all"), errors])
    table = both.groupby("horizon", sort=False).mean().reset_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        extra = table["backup_error"] / table["error"] - 1
    return table.assign(extra=extra)


def _verdict(result: dict, extra: float, names: str, confidence) -> str:
    """Describes the cost and how sure it is."""
    count = result["origins"]
    dates = f"{count} past forecast date" + ("s" if count != 1 else "")
    if result["status"] == "identical" or np.isnan(extra):
        return f"Leaving out {names} made no difference on {dates}."
    if np.isinf(extra):
        return f"Only the model with {names} made no error on {dates}."
    side = "higher" if extra > 0 else "lower"
    text = f"Without {names} the error is {abs(extra):.1%} {side} on {dates}."
    if result["status"] == "too_few":
        text += " That is a rough number. Use more windows in fit to be sure."
    else:
        low, high = (
            result[side] / result["no_change"] for side in ("lower", "upper")
        )
        text += f" The {confidence:.0%} range is {low:.0%} to {high:.0%}."
    if extra <= 0:
        text += f" Try a predictor that leaves {names} out of known."
    return text


def build(config, state, confidence: float) -> FallbackReport:
    """Compares both models at every past forecast date.

    Args:
        config: Settings of the predictor.
        state: The fitted main model with its backup.
        confidence: Level of the range around the extra error.
    """
    confidence = _validation.share(confidence, "confidence", 0.5)
    if not config.missing_inputs:
        raise ValueError(
            "There is no backup model. Create the predictor with "
            'missing_inputs="fallback"'
        )
    rows = _errors(state)
    table = _table(rows)
    extra = float(table["extra"].iloc[0])
    names = " and ".join(config.missing_inputs)
    result = no_change.summarize(rows, confidence)
    return FallbackReport(
        _verdict(result, extra, names, confidence), extra, table
    )
