# SPDX-License-Identifier: SUL-1.0
"""Calibration groups and loss reduction shared by quantile selection folds."""

from collections import abc
import dataclasses
import fractions
import math

import numpy as np
import pandas as pd

from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import distribution
from falak_ml.forecast.panel import _series_ids

Groups = str | abc.Mapping[str | int, str | int]


def _codes(ids, groups):
    """Checks and encodes the partition once, independent of outcome values."""
    if isinstance(groups, abc.Mapping):
        keys = _series_ids(pd.DataFrame({"unique_id": list(groups)}))
        if set(keys) != set(ids):
            raise ValueError("Expected calibration groups for exactly all IDs")
        labels = _series_ids(pd.DataFrame({"unique_id": list(groups.values())}))
        return (
            "group",
            dict(zip(keys, pd.factorize(labels)[0], strict=True)),
            dict(zip(keys, labels, strict=True)),
        )
    if isinstance(groups, str):
        if groups == "series":
            return groups, {key: index for index, key in enumerate(ids)}, groups
        if groups == "pooled":
            return groups, {key: 0 for key in ids}, groups
    raise ValueError("Expected pooled, series or a calibration group mapping")


@dataclasses.dataclass(frozen=True)
class Policy:
    """A fixed partition, quantile grid and fallback rule for one search."""

    scope: str
    codes: dict
    levels: tuple[float, ...]
    required: int
    fallback: str
    average: str
    groups: Groups

    def check(self, count: int, setting: str) -> None:
        """Rejects inadequate tails even when a lead has zero loss weight."""
        if count < self.required:
            raise ValueError(
                f"Insufficient released errors ({count}) for quantiles "
                f"{self.levels}, need at least {self.required}. "
                f"Increase {setting}."
            )

    def forecast(self, fit: fitting.Fit, targets: pd.DataFrame) -> pd.DataFrame:
        """Uses one common error sample for all levels of a given target."""
        if self.scope == "pooled":
            return calibration.quantiles(
                fit,
                targets.assign(calibration_scope="pooled"),
                ("horizon",),
                self.levels,
            )

        # Encode the partition in the ID field for Predictor's rank calculator.
        # A reserved code selects the full lead pool for sparse groups only.
        source = calibration.evidence(fit)
        grouped = source.assign(unique_id=source["unique_id"].map(self.codes))
        requests = targets.assign(
            unique_id=targets["unique_id"].map(self.codes),
            _original_id=targets["unique_id"],
        )
        keys = ["model", "horizon", "unique_id"]
        counts = grouped.groupby(keys).size()
        index = pd.MultiIndex.from_frame(requests[keys])
        sparse = counts.reindex(index, fill_value=0).to_numpy() < self.required
        if sparse.any():
            if self.fallback == "error":
                raise ValueError(
                    "Insufficient group errors. Increase warmup_windows or "
                    "step, or use fallback='pooled'."
                )
            grouped = pd.concat(
                [grouped, source.assign(unique_id=-1)], ignore_index=True
            )
            requests.loc[sparse, "unique_id"] = -1
        requests["calibration_scope"] = np.where(sparse, "pooled", self.scope)
        result = calibration.quantiles(
            dataclasses.replace(fit, calibration=grouped),
            requests,
            ("horizon", "unique_id"),
            self.levels,
        )
        result["unique_id"] = result.pop("_original_id")
        return result


def policy(ids, groups: Groups, levels, fallback, average, windows) -> Policy:
    """Checks deployment counts and sets the required sample size."""
    if not isinstance(average, str) or average not in ("micro", "macro"):
        raise ValueError("Expected average='micro' or 'macro'")
    if not isinstance(fallback, str) or fallback not in ("pooled", "error"):
        raise ValueError("Expected fallback='pooled' or 'error'")
    scope, codes, partition = _codes(ids, groups)
    probabilities = (fractions.Fraction(str(q)) for q in levels)
    tail = min(min(q, 1 - q) for q in probabilities)
    required = math.ceil(1 / tail) - 1
    result = Policy(
        scope,
        codes,
        tuple(levels.tolist()),
        required,
        fallback,
        average,
        partition,
    )
    smallest = len(ids)
    if fallback == "error":
        smallest = min(pd.Series(codes).value_counts())
    result.check(windows * smallest, "calibration_windows")
    return result


def _losses(rows, horizon_weight):
    """Returns raw loss and weighted quantile loss for one scoring unit."""
    weights = _lead_weights.row_weights(rows, horizon_weight)
    losses = rows["pinball"].to_numpy(dtype=np.longdouble)
    actual = rows["actual"].to_numpy(dtype=np.longdouble)
    pinball = _lead_weights.mean(losses, weights)
    volume = _lead_weights.mean(np.abs(actual), weights)
    return pinball, 2 * pinball / volume if volume else np.nan


def rank_models(validation, horizon_weight, average):
    """Ranks by pooled loss or equal-series normalized loss on a paired grid."""
    scores = distribution.distribution_rows(validation)
    scores = _lead_weights.supported(scores, horizon_weight)
    results = []
    for name, rows in scores.groupby("model", sort=False):
        if average == "micro":
            pinball, wql = _losses(rows, horizon_weight)
        else:
            series = [
                _losses(frame, horizon_weight)
                for _, frame in rows.groupby("unique_id", sort=False)
            ]
            if any(np.isnan(ratio) for _, ratio in series):
                raise ValueError(
                    "Macro WQL requires positive absolute target volume "
                    "for every scored series"
                )
            pinball, wql = np.mean(series, axis=0)
        results.append(
            {
                "model": name,
                "n": len(rows) // rows["quantile"].nunique(),
                "pinball": float(pinball),
                "wql": float(wql),
            }
        )
    return pd.DataFrame(results).sort_values(
        "pinball" if average == "micro" else "wql",
        ignore_index=True,
        kind="stable",
    )


def rolling(trial: fitting.Fit, windows, rule):
    """Replays expanding calibration at each scored issue time."""
    rows = trial.validation
    parts = []
    for origin in sorted(rows["origin"].unique())[-windows:]:
        available = rows["available_at"].lt(origin) & rows["origin"].lt(origin)
        errors = rows.loc[available]
        targets = rows.loc[rows["origin"] == origin]
        counts = errors.groupby(["model", "horizon"]).size()
        groups = targets.groupby(["model", "horizon"]).size().index
        rule.check(
            counts.reindex(groups, fill_value=0).min(),
            "warmup_windows or step",
        )
        targets = targets.assign(point_prediction=targets["prediction"])
        parts.append(
            rule.forecast(
                dataclasses.replace(trial, calibration=errors), targets
            )
        )
    return pd.concat(parts, ignore_index=True)


def with_ensemble(frame):
    """Records the single winner under both Predictor forecast names."""
    return pd.concat([frame, frame.assign(model="ensemble")], ignore_index=True)
