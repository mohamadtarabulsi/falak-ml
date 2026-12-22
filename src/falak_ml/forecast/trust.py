# SPDX-License-Identifier: SUL-1.0
"""Collect every reason to trust or doubt a fitted predictor in one report."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _trust_checks as checks
from falak_ml.forecast.data import DataSource


def summary(table: pd.DataFrame) -> str:
    """Counts the checks that passed, failed or could not run."""
    counts = table["status"].value_counts()
    return ", ".join(
        f"{counts[name]} {word}"
        for name, word in (
            (checks.PASS, "passed"),
            (checks.FAIL, "failed"),
            (checks.UNKNOWN, "not checked"),
        )
        if name in counts
    )


def lines(table: pd.DataFrame) -> list[str]:
    """Writes each check with its finding and the next step."""
    text = []
    for row in table.itertuples():
        text.append(f"{row.status.upper():<12} {row.check}: {row.finding}")
        if row.next_step:
            text.append(" " * 13 + f"Next: {row.next_step}")
    return text


@dataclasses.dataclass(frozen=True, eq=False)
class TrustReport:
    """Results of the checks that a forecast should survive before use.

    Attributes:
        table: One row per check with its status (pass, fail or not checked),
            the finding in words and the next step.
    """

    table: pd.DataFrame

    @property
    def failures(self) -> tuple[str, ...]:
        """Names of the failed checks."""
        return tuple(
            self.table.loc[self.table["status"] == checks.FAIL, "check"]
        )

    @property
    def passed(self) -> bool | np.bool_:
        """Whether no check failed and at least one ran."""
        return not self.failures and (self.table["status"] == checks.PASS).any()

    def __str__(self) -> str:
        title = f"Trust report: {summary(self.table)}"
        return "\n".join([title, "", *lines(self.table)])


def build(
    config: fitting.Config,
    fit: fitting.Fit,
    test: DataSource | None,
    retrain: bool,
) -> TrustReport:
    """Runs the checks from the cheapest to the slowest."""
    rows = checks.evidence(fit)
    found = [
        checks.inputs(config, fit),
        *checks.simple(config, fit, rows),
        checks.ranges(fit),
    ]
    if retrain:
        found += [
            checks.shuffled(config, fit, rows),
            checks.stable(config, fit, rows),
        ]
    found.append(checks.final_look(config, fit, rows, test))
    return TrustReport(pd.DataFrame(found))
