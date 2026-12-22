# SPDX-License-Identifier: SUL-1.0
"""Collect every reason to trust or doubt a fitted predictor in one report."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _trust_checks as checks
from falak_ml.forecast.data import DataSource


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
    def passed(self) -> bool:
        """Whether no check failed and at least one ran."""
        return not self.failures and (self.table["status"] == checks.PASS).any()

    def __str__(self):
        counts = self.table["status"].value_counts()
        title = ", ".join(
            f"{counts[name]} {word}"
            for name, word in (
                (checks.PASS, "passed"),
                (checks.FAIL, "failed"),
                (checks.UNKNOWN, "not checked"),
            )
            if name in counts
        )
        lines = [f"Trust report: {title}", ""]
        for row in self.table.itertuples():
            lines.append(f"{row.status.upper():<12} {row.check}: {row.finding}")
            if row.next_step:
                lines.append(" " * 13 + f"Next: {row.next_step}")
        return "\n".join(lines)


def build(
    config: fitting.Config,
    fit: fitting.Fit,
    test: DataSource | None,
    retrain: bool,
) -> TrustReport:
    """Runs the checks from the cheapest to the slowest."""
    rows = checks.evidence(fit)
    lines = [
        checks.inputs(config, fit),
        *checks.simple(config, fit, rows),
        checks.ranges(fit),
    ]
    if retrain:
        lines += [
            checks.shuffled(config, fit, rows),
            checks.stable(config, fit, rows),
        ]
    lines.append(checks.final_look(config, fit, rows, test))
    return TrustReport(pd.DataFrame(lines))
