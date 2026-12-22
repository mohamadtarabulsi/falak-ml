# SPDX-License-Identifier: SUL-1.0
"""Applies drift and performance thresholds to monitoring reports."""

import dataclasses
import math
import typing

if typing.TYPE_CHECKING:
    from falak_ml import monitoring


def evaluate(report: "monitoring.Report") -> "monitoring.Report":
    """Applies limits only to comparisons with enough data on both sides."""
    limits = report.thresholds
    alerts = []
    insufficient = []

    def check(
        name: str,
        value: float | None,
        limit: float,
        size: int,
        margin: float = 0.0,
    ) -> None:
        if value is None or size < limits.min_samples:
            insufficient.append(name)
        elif value > limit and value - limit > margin:
            alerts.append(name)

    count = min(report.reference_count, report.observations)
    for name, gap in report.feature_drift:
        check(f"feature:{name}", gap, limits.max_drift, count)
    if report.prediction_drift is not None:
        count = min(report.reference_predictions, report.observations)
        check(
            "prediction_drift", report.prediction_drift, limits.max_drift, count
        )
    # An error like 0.4 - 0.3 can land two floats above 0.1. Allow
    # that much rounding for a positive loss limit. Keep zero strict.
    unit = math.ulp(report.loss) if report.loss is not None else 0.0
    if limits.max_loss is not None:
        maximum = limits.max_loss
        margin = 2 * unit if maximum else 0.0
        check("loss", report.loss, maximum, report.resolved, margin=margin)
    if limits.max_loss_increase is not None:
        count = min(report.reference_predictions, report.resolved)
        check(
            "loss_increase",
            report.loss_increase,
            limits.max_loss_increase,
            count,
            margin=unit,
        )
    if limits.max_target_drift is not None:
        check(
            "target_drift",
            report.target_drift,
            limits.max_target_drift,
            min(report.reference_count, report.resolved),
        )
    if limits.max_loss_drift is not None:
        check(
            "loss_drift",
            report.loss_drift,
            limits.max_loss_drift,
            min(report.reference_predictions, report.resolved),
        )
    if limits.max_abs_bias is not None:
        bound = limits.max_abs_bias
        value = abs(report.bias) if report.bias is not None else None
        margin = 2 * math.ulp(value) if bound and value is not None else 0.0
        check("abs_bias", value, bound, report.resolved, margin)
    status = "insufficient_data" if insufficient else "ok"
    return dataclasses.replace(
        report,
        status="alert" if alerts else status,
        alerts=tuple(alerts),
        insufficient=tuple(insufficient),
    )
